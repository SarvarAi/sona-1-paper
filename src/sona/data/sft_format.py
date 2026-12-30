"""Instruction-tuning examples in Gemma's own chat format, tokenized and packed into rows.

Plan Section 1.3: Sona uses the base model's own chat template. Gemma 3 base (``-pt``)
models ship without one, so the template of Google's instruction-tuned Gemma 3
(``gemma-3-1b-it``) is used, written out here and checked against that tokenizer's own
template in the tests::

    <bos><start_of_turn>user
    {system}\\n\\n{user}<end_of_turn>
    <start_of_turn>model
    {answer}<end_of_turn>
    ...

A system prompt has no turn of its own: it goes in front of the first user message.
Message texts are stripped, as the template does.

Only the model's answers are learned: a token is a training target when it is part of an
answer or the ``<end_of_turn>`` that closes it (so the model learns to stop). The user's
text, the system prompt and the turn markers are context only.

Packing (:func:`pack`) puts several examples into one row of ``seq_len + 1`` tokens. Every
example starts with ``<bos>`` and its own positions (0, 1, 2, ...); the trainer passes those
positions to the model, which then lets every token see only its own example (transformers
builds a block-diagonal causal mask from restarting positions). Rows are filled first-fit
in a seeded order; what is left over is padding that is never a target.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

Message = dict[str, str]
ROLES = ("system", "user", "assistant")

START = "<start_of_turn>"
END = "<end_of_turn>"


def check_messages(messages: Sequence[Message]) -> None:
    """An optional system message, then user and assistant turns in turn, ending with one
    assistant answer. Raises ValueError otherwise."""
    if not messages:
        raise ValueError("an example needs messages")
    rest = list(messages)
    if rest[0]["role"] == "system":
        rest = rest[1:]
    if not rest or len(rest) % 2:
        raise ValueError("after the system prompt: user/assistant pairs, ending with an answer")
    for index, message in enumerate(rest):
        expected = "user" if index % 2 == 0 else "assistant"
        if message.get("role") != expected:
            raise ValueError(
                f"message {index}: expected role {expected}, got {message.get('role')}"
            )
        if not str(message.get("content", "")).strip():
            raise ValueError(f"message {index} ({expected}) is empty")


def render_pieces(messages: Sequence[Message]) -> list[tuple[str, bool]]:
    """The chat text as pieces, each marked True when it is a training target.

    Concatenating the pieces gives exactly Gemma 3's template text (without ``<bos>``)."""
    check_messages(messages)
    prefix = ""
    rest = list(messages)
    if rest[0]["role"] == "system":
        prefix = rest[0]["content"] + "\n\n"
        rest = rest[1:]
    pieces: list[tuple[str, bool]] = []
    for index, message in enumerate(rest):
        if message["role"] == "user":
            text = (prefix if index == 0 else "") + message["content"].strip()
            pieces.append((f"{START}user\n{text}{END}\n", False))
        else:
            pieces.append((f"{START}model\n", False))
            pieces.append((message["content"].strip() + END, True))
            pieces.append(("\n", False))
    return pieces


def render_text(messages: Sequence[Message]) -> str:
    """The template text of a conversation (without ``<bos>``)."""
    return "".join(text for text, _ in render_pieces(messages))


@dataclass
class Encoded:
    """One example as token ids with a target mask (1 = learned)."""

    ids: list[int]
    target: list[int]

    def __len__(self) -> int:
        return len(self.ids)


def encode_example(
    messages: Sequence[Message],
    encode: Callable[[str], list[int]],
    bos_id: int,
) -> Encoded:
    """Tokenize piece by piece, so the target mask follows the pieces exactly.

    ``encode`` must not add special tokens; the turn markers are single tokens in Gemma's
    vocabulary, so tokenizing the pieces separately gives the same ids as the whole text
    (checked in the tests).
    """
    ids = [bos_id]
    target = [0]
    for text, learned in render_pieces(messages):
        piece = encode(text)
        ids.extend(piece)
        target.extend([1 if learned else 0] * len(piece))
    return Encoded(ids, target)


@dataclass
class PackedSFT:
    """Packed rows: ``tokens`` (N, L+1) uint32, ``target`` (N, L+1) uint8 (1 where the token
    is learned as the next token of the one before it), ``positions`` (N, L+1) uint16."""

    tokens: np.ndarray
    target: np.ndarray
    positions: np.ndarray
    examples_per_row: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.tokens.shape[0])


def pack(
    examples: Sequence[Encoded],
    seq_len: int,
    pad_id: int,
    seed: int,
) -> tuple[PackedSFT, list[int]]:
    """First-fit packing of examples into rows of ``seq_len + 1`` tokens.

    Examples longer than a row are left out; their indices are returned as the second value.
    The order of examples is shuffled with ``seed`` first, so each row mixes tasks.
    """
    width = seq_len + 1
    order = np.random.default_rng(seed).permutation(len(examples))
    rows: list[list[int]] = []  # example indices per row
    free = np.zeros(max(len(examples), 1), dtype=np.int64)  # room left in each row
    too_long: list[int] = []
    for index in order.tolist():
        size = len(examples[index])
        if size > width:
            too_long.append(index)
            continue
        fits = np.flatnonzero(free[: len(rows)] >= size)
        if len(fits):
            row = int(fits[0])
            rows[row].append(index)
            free[row] -= size
        else:
            rows.append([index])
            free[len(rows) - 1] = width - size
    tokens = np.full((len(rows), width), pad_id, dtype=np.uint32)
    target = np.zeros((len(rows), width), dtype=np.uint8)
    positions = np.zeros((len(rows), width), dtype=np.uint16)
    for row, members in enumerate(rows):
        at = 0
        for index in members:
            example = examples[index]
            size = len(example)
            tokens[row, at : at + size] = example.ids
            target[row, at : at + size] = example.target
            positions[row, at : at + size] = np.arange(size, dtype=np.uint16)
            at += size
        # padding: its own block of positions, never a target
        positions[row, at:] = np.arange(width - at, dtype=np.uint16)
    return PackedSFT(tokens, target, positions, [len(m) for m in rows]), sorted(too_long)


def write_packed(folder: Path, packed: PackedSFT) -> dict[str, Any]:
    """Write the three arrays (``.npy``) and return their sha256 for the manifest."""
    folder.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name in ("tokens", "target", "positions"):
        path = folder / f"{name}.npy"
        np.save(path, getattr(packed, name))
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def read_packed(folder: Path, mmap: bool = True) -> PackedSFT:
    mode = "r" if mmap else None
    return PackedSFT(
        np.load(folder / "tokens.npy", mmap_mode=mode),
        np.load(folder / "target.npy", mmap_mode=mode),
        np.load(folder / "positions.npy", mmap_mode=mode),
    )


def example_id(task: str, source: str, key: str) -> str:
    """A stable id: task, source and a short hash of the source-side key."""
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return f"{task}:{source}:{digest}"


def write_jsonl(path: Path, items: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return count
