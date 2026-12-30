"""Language-model interface for the evaluation suite, and its Hugging Face implementation.

Every task in ``sona.eval.tasks`` talks to a model through three calls:

* ``loglikelihood``: the log-probability of a continuation given a context (multiple choice,
  classification);
* ``generate``: greedy text until a stop string (translation, script conversion, summaries);
* ``rolling_nll``: the negative log-likelihood of whole texts (perplexity, bits per byte).

``HFCausalLM`` imports torch and transformers only when it is created, so the rest of the
package (and its tests, which use a fake model) runs without them.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import math
import re
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from sona.data.sft_format import END, START

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoglikelihoodRequest:
    """Score ``continuation`` after ``context``. A trailing space of the context moves to the
    continuation, so ``"Javob:"`` + ``" A"`` and ``"Javob: "`` + ``"A"`` tokenize the same."""

    context: str
    continuation: str


@dataclass(frozen=True)
class GenerationRequest:
    """Greedy decoding of at most ``max_new_tokens`` tokens, cut at the first stop string.

    ``chat``: the prompt is a user message of an instruction-tuned model. It is put in the
    model's own chat format (``chat_format`` of :class:`HFCausalLM`, by default Gemma's turn
    markers from ``sona.data.sft_format``), and the answer ends where the model closes its
    turn; ``stop`` is then usually empty."""

    prompt: str
    max_new_tokens: int
    stop: tuple[str, ...] = ("\n",)
    chat: bool = False


class LanguageModel(Protocol):
    name: str

    def loglikelihood(self, requests: Sequence[LoglikelihoodRequest]) -> list[float]: ...

    def generate(self, requests: Sequence[GenerationRequest]) -> list[str]: ...

    def rolling_nll(self, texts: Sequence[str]) -> list[float]: ...


def cut_at_stop(text: str, stop: Sequence[str]) -> str:
    """Text up to the first stop string, without surrounding white space."""
    cut = len(text)
    for item in stop:
        if item:
            position = text.find(item)
            if position != -1:
                cut = min(cut, position)
    return text[:cut].strip()


#: Gemma's chat format, up to where the model's answer starts (Sona and its relatives).
GEMMA_CHAT = f"{START}user\n{{message}}{END}\n{START}model\n"


def chat_prompt(message: str, chat_format: str = GEMMA_CHAT) -> str:
    """A user message in a model's chat format, up to where the model's answer starts."""
    if chat_format.count("{message}") != 1:
        raise ValueError("a chat format must hold {message} exactly once")
    return chat_format.replace("{message}", message.strip())


#: Apostrophes of Uzbek words: after o or g, or inside a word, but not English endings ('s).
_APST_RE = re.compile(
    r"(?<=[oOgG])[\u2019\u2018\u201a\u201b\u02bb\u02bc\u02bd\u02be\u02bf\u02c8\u02ca\u02cb\u02cc\u02cd'`]"
    r"(?!(?:s|t|re|ve|ll|d|m)\b)"
    r"|(?<=[A-Za-z])[\u2019\u2018\u201a\u201b\u02bb\u02bc\u02bd\u02be\u02bf\u02c8\u02ca\u02cb\u02cc\u02cd'`]"
    r"(?=[A-Za-z])(?!(?:s|t|re|ve|ll|d|m)\b)"
)


def apostrophes_to_apst(text: str) -> str:
    """Uzbek apostrophes as the letters APST, the spelling the alloma models were trained on.

    Their model cards ask for this replacement before the tokenizer (which deletes the official
    letters U+02BB and U+02BC) and for the reverse on the output. English contractions and
    possessives stay, as the cards leave English text alone."""
    return _APST_RE.sub("APST", text)


#: ``text_filter`` settings: (before the tokenizer, after decoding).
TEXT_FILTERS: dict[str, tuple[Callable[[str], str], Callable[[str], str]]] = {
    "apst": (apostrophes_to_apst, lambda text: text.replace("APST", "'")),
}


def split_context(context: str, continuation: str) -> tuple[str, str]:
    """Move trailing white space of the context to the start of the continuation."""
    stripped = context.rstrip()
    return stripped, context[len(stripped) :] + continuation


@dataclass
class _Scoring:
    """One forward pass to score: ``ids[target_start:]`` given everything before it."""

    index: int
    ids: list[int]
    target_start: int


@dataclass
class ModelStats:
    """Counters written to the results file, to estimate GPU hours for later runs."""

    forward_tokens: int = 0
    generated_tokens: int = 0
    truncated_requests: int = 0
    oom_splits: int = 0
    seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    notes: list[str] = field(default_factory=list)


class HFCausalLM:
    """A causal language model from the Hugging Face hub (or a local folder).

    ``batch_tokens`` bounds padded tokens per forward pass; it is lowered automatically for
    large vocabularies, since the logits of a batch take ``tokens x vocabulary x 4`` bytes.
    """

    def __init__(
        self,
        name: str,
        path: str,
        revision: str | None = None,
        dtype: str = "float16",
        device: str | None = None,
        trust_remote_code: bool = False,
        max_length: int = 4096,
        batch_tokens: int = 16384,
        logits_budget_gb: float = 3.0,
        max_batch_size: int = 64,
        generation_batch_tokens: int = 32768,
        device_map: str | None = None,
        generation: str = "hf",
        load_on_device: bool = False,
        chat_format: str = GEMMA_CHAT,
        text_filter: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = name
        self.stats = ModelStats()
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.max_length = max_length
        self.max_batch_size = max_batch_size
        self.generation_batch_tokens = generation_batch_tokens
        if generation not in ("hf", "greedy_loop"):
            raise ValueError(f"generation must be 'hf' or 'greedy_loop', got {generation!r}")
        # greedy_loop: our own greedy decoding with a KV cache, for remote model code that
        # rejects arguments transformers' generate() passes (MustaqiLLM with transformers 5.27)
        self.generation = generation
        self.chat_format = chat_format
        unchanged = (lambda text: text, lambda text: text)
        self.text_in, self.text_out = TEXT_FILTERS[text_filter] if text_filter else unchanged

        self.tokenizer = AutoTokenizer.from_pretrained(
            path, revision=revision, trust_remote_code=trust_remote_code
        )
        self.dtype_name = dtype
        kwargs: dict[str, Any] = {
            "revision": revision,
            "trust_remote_code": trust_remote_code,
            # autocast_float16: weights in float32, matrix products in float16 (Gemma 3
            # overflows in plain float16; this keeps its loss equal to float32 at 16-bit speed)
            "dtype": torch.float32 if dtype == "autocast_float16" else getattr(torch, dtype),
        }
        if load_on_device and not device_map and str(device).startswith("cuda"):
            # Large models: load straight onto the GPU instead of through CPU memory (two
            # 10 GB copies at once, one per GPU, would crowd a 29 GB Kaggle machine).
            device_map = str(device)
        if device_map:
            kwargs["device_map"] = device_map
        started = time.time()
        self.model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
        if not device_map:
            self.model.to(device)
        self.model.eval()
        self.stats.seconds["load"] += time.time() - started
        self.input_device = next(self.model.parameters()).device
        self.autocast = dtype == "autocast_float16"

        vocab = self.model.get_output_embeddings().weight.shape[0]
        # Logits of a batch take tokens x vocabulary x 2 bytes (4 in float32); a single
        # sequence longer than the budget still runs alone (Gemma 3 has 262k entries: 2048
        # tokens = 1.1 GB). A batch that still runs out of memory is split (_each_batch).
        by_logits = int(logits_budget_gb * 1e9 / (vocab * (4 if dtype == "float32" else 2)))
        self.batch_tokens = max(1024, min(batch_tokens, by_logits))
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id or 0
        self.prefix = self._special_prefix()
        self.document_start = self.prefix or [
            self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else self.pad_id
        ]
        self.parameters = sum(p.numel() for p in self.model.parameters())
        log.info(
            "%s: %.0fM parameters, %s on %s, vocabulary %d, batch tokens %d, prefix %s",
            name,
            self.parameters / 1e6,
            dtype,
            self.input_device,
            vocab,
            self.batch_tokens,
            self.prefix,
        )

    def _precision(self) -> Any:
        """float16 autocast for ``autocast_float16``, else nothing."""
        if not self.autocast:
            return contextlib.nullcontext()
        return self.torch.autocast(self.input_device.type, dtype=self.torch.float16)

    # ------------------------------------------------------------------ tokenization

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer(self.text_in(text), add_special_tokens=False)["input_ids"]

    def _special_prefix(self) -> list[int]:
        """Tokens the tokenizer puts before any text by default (BOS for Gemma and Llama)."""
        plain = self._encode("Salom")
        full = self.tokenizer("Salom")["input_ids"]
        for start in range(len(full) - len(plain) + 1):
            if full[start : start + len(plain)] == plain:
                return list(full[:start])
        return []

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        context, continuation = split_context(context, continuation)
        context_ids = self._encode(context)
        whole = self._encode(context + continuation)
        if whole[: len(context_ids)] == context_ids and len(whole) > len(context_ids):
            continuation_ids = whole[len(context_ids) :]
        else:
            continuation_ids = self._encode(continuation)
        start = self.prefix if context_ids else self.document_start
        return start + context_ids, continuation_ids

    # ------------------------------------------------------------------ scoring

    def _batches(self, lengths: list[int], budget: int) -> list[list[int]]:
        """Indices grouped so that (longest length x batch size) stays within ``budget``."""
        order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
        batches: list[list[int]] = []
        current: list[int] = []
        for index in order:
            longest = lengths[current[0]] if current else lengths[index]
            if current and (
                longest * (len(current) + 1) > budget or len(current) >= self.max_batch_size
            ):
                batches.append(current)
                current = []
            current.append(index)
        if current:
            batches.append(current)
        return batches

    def _each_batch(self, batches: list[list[int]], run: Callable[[list[int]], None]) -> None:
        """Call ``run`` on every batch. A batch that runs out of GPU memory is split in half
        and retried; results do not depend on batching (see :meth:`check_padding`)."""
        torch = self.torch
        pending = list(batches)
        while pending:
            batch = pending.pop(0)
            failed = False
            try:
                run(batch)
            except torch.OutOfMemoryError:
                if len(batch) == 1:
                    raise
                failed = True
            if failed:  # outside the except block, so the failed batch's tensors are freed
                gc.collect()
                if self.input_device.type == "cuda":
                    torch.cuda.empty_cache()
                elif self.input_device.type == "mps":
                    torch.mps.empty_cache()
                self.stats.oom_splits += 1
                half = len(batch) // 2
                pending[:0] = [batch[:half], batch[half:]]

    def _truncate(self, ids: list[int], target_start: int) -> tuple[list[int], int]:
        if len(ids) <= self.max_length:
            return ids, target_start
        self.stats.truncated_requests += 1
        drop = len(ids) - self.max_length
        if drop >= target_start:
            # the target alone is longer than the model's window: its first tokens are lost
            return ids[drop:], 1
        return ids[drop:], target_start - drop

    def _score(self, items: list[_Scoring]) -> dict[int, float]:
        """Sum of log-probabilities of each item's target tokens (right padding)."""
        torch = self.torch
        results: dict[int, float] = {}
        prepared = [self._truncate(item.ids, item.target_start) for item in items]
        lengths = [len(ids) for ids, _ in prepared]

        def run(batch: list[int]) -> None:
            width = max(lengths[i] for i in batch)
            input_ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, index in enumerate(batch):
                ids = prepared[index][0]
                input_ids[row, : len(ids)] = torch.tensor(ids)
                mask[row, : len(ids)] = 1
            with torch.inference_mode(), self._precision():
                logits = self.model(
                    input_ids=input_ids.to(self.input_device),
                    attention_mask=mask.to(self.input_device),
                    use_cache=False,
                ).logits
            self.stats.forward_tokens += len(batch) * width
            for row, index in enumerate(batch):
                ids, start = prepared[index]
                targets = torch.tensor(ids[start:], device=logits.device)
                total = 0.0
                for first in range(start - 1, len(ids) - 1, 512):  # bounded float32 copies
                    last = min(first + 512, len(ids) - 1)
                    chunk = torch.log_softmax(logits[row, first:last].float(), dim=-1)
                    wanted = targets[first - start + 1 : last - start + 1]
                    total += chunk.gather(1, wanted[:, None]).sum().item()
                results[items[index].index] = total
            del logits

        self._each_batch(self._batches(lengths, self.batch_tokens), run)
        return results

    def _next_token_logprobs(
        self, contexts: list[list[int]], wanted: list[list[int]] | None = None
    ) -> list[Any]:
        """Log-probabilities of the next token after each context (right padding): the
        values for the ``wanted`` token ids of each context, or whole vectors (checks only)."""
        torch = self.torch
        out: list[Any] = [None] * len(contexts)
        prepared = [c[-self.max_length :] for c in contexts]
        lengths = [len(c) for c in prepared]

        def run(batch: list[int]) -> None:
            width = max(lengths[i] for i in batch)
            input_ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, index in enumerate(batch):
                input_ids[row, : lengths[index]] = torch.tensor(prepared[index])
                mask[row, : lengths[index]] = 1
            with torch.inference_mode(), self._precision():
                logits = self.model(
                    input_ids=input_ids.to(self.input_device),
                    attention_mask=mask.to(self.input_device),
                    use_cache=False,
                ).logits
            self.stats.forward_tokens += len(batch) * width
            for row, index in enumerate(batch):
                last = torch.log_softmax(logits[row, lengths[index] - 1].float(), dim=-1)
                if wanted is None:
                    out[index] = last.cpu()
                else:
                    out[index] = last[wanted[index]].tolist()
            del logits

        self._each_batch(self._batches(lengths, self.batch_tokens), run)
        return out

    def loglikelihood(self, requests: Sequence[LoglikelihoodRequest]) -> list[float]:
        started = time.time()
        encoded = [self._encode_pair(r.context, r.continuation) for r in requests]
        groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for index, (context_ids, _) in enumerate(encoded):
            groups[tuple(context_ids)].append(index)
        single_contexts: list[list[int]] = []
        single_members: list[list[int]] = []
        multi: list[_Scoring] = []
        for context_ids, members in groups.items():
            if len(members) > 1 and all(len(encoded[i][1]) == 1 for i in members):
                single_contexts.append(list(context_ids))
                single_members.append(members)
            else:
                for i in members:
                    ids = encoded[i][0] + encoded[i][1]
                    multi.append(_Scoring(i, ids, len(encoded[i][0])))
        results: list[float] = [math.nan] * len(requests)
        wanted = [[encoded[i][1][0] for i in members] for members in single_members]
        scores = self._next_token_logprobs(single_contexts, wanted)
        for members, values in zip(single_members, scores, strict=True):
            for i, value in zip(members, values, strict=True):
                results[i] = value
        for index, value in self._score(multi).items():
            results[index] = value
        self.stats.seconds["loglikelihood"] += time.time() - started
        return results

    def rolling_nll(self, texts: Sequence[str], stride_fraction: float = 0.75) -> list[float]:
        """Total negative log-likelihood (nats) of every token of each text.

        The text follows the tokenizer's start tokens (or its end-of-text token), so the first
        token is scored too. Long texts are read in windows of ``max_length`` tokens that move
        by ``stride_fraction`` of a window, so every token keeps a long left context.
        """
        started = time.time()
        window = min(self.max_length, 2048)
        stride = max(1, int(window * stride_fraction))
        items: list[_Scoring] = []
        owner: list[int] = []
        for text_index, text in enumerate(texts):
            sequence = self.document_start + self._encode(text)
            first = len(self.document_start)
            begin = first
            while begin < len(sequence):
                end = min(begin + stride, len(sequence))
                window_start = max(0, end - window)
                items.append(_Scoring(len(items), sequence[window_start:end], begin - window_start))
                owner.append(text_index)
                begin = end
        scores = self._score(items)
        totals = [0.0] * len(texts)
        for item in items:
            totals[owner[item.index]] -= scores[item.index]
        self.stats.seconds["rolling_nll"] += time.time() - started
        return totals

    # ------------------------------------------------------------------ generation

    def generate(self, requests: Sequence[GenerationRequest]) -> list[str]:
        torch = self.torch
        started = time.time()
        outputs: list[str] = [""] * len(requests)
        by_settings: dict[tuple[int, tuple[str, ...], bool], list[int]] = defaultdict(list)
        for index, request in enumerate(requests):
            by_settings[(request.max_new_tokens, request.stop, request.chat)].append(index)
        for (max_new, stop, chat), members in by_settings.items():
            room = self.max_length - max_new
            end_of_answer = {"eos_token_id": self._chat_end_ids()} if chat else {}
            prompts = []
            for i in members:
                text = requests[i].prompt
                if chat:
                    text = chat_prompt(text, self.chat_format)
                ids = self.prefix + self._encode(text)
                if len(ids) > room:
                    self.stats.truncated_requests += 1
                    ids = self.prefix + ids[len(ids) - room + len(self.prefix) :]
                prompts.append(ids)
            lengths = [len(p) + max_new for p in prompts]

            def run(
                batch: list[int],
                prompts: list[list[int]] = prompts,
                members: list[int] = members,
                max_new: int = max_new,
                stop: tuple[str, ...] = stop,
                end_of_answer: dict[str, list[int]] = end_of_answer,
            ) -> None:
                width = max(len(prompts[i]) for i in batch)
                input_ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
                mask = torch.zeros((len(batch), width), dtype=torch.long)
                for row, index in enumerate(batch):
                    ids = prompts[index]
                    input_ids[row, width - len(ids) :] = torch.tensor(ids)
                    mask[row, width - len(ids) :] = 1
                if self.generation == "greedy_loop":
                    if end_of_answer:
                        raise ValueError("chat requests need generation: hf")
                    generated = self._greedy_loop(input_ids, mask, max_new, stop)
                else:
                    with torch.inference_mode(), self._precision():
                        generated = self.model.generate(
                            input_ids=input_ids.to(self.input_device),
                            attention_mask=mask.to(self.input_device),
                            max_new_tokens=max_new,
                            do_sample=False,
                            temperature=None,
                            top_p=None,
                            top_k=None,
                            stop_strings=list(stop) or None,
                            tokenizer=self.tokenizer,
                            pad_token_id=self.pad_id,
                            **end_of_answer,
                        )
                new = generated[:, width:]
                self.stats.generated_tokens += int((new != self.pad_id).sum().item())
                self.stats.forward_tokens += len(batch) * width
                for row, index in enumerate(batch):
                    text = self.tokenizer.decode(new[row], skip_special_tokens=True)
                    outputs[members[index]] = self.text_out(cut_at_stop(text, stop))

            self._each_batch(self._batches(lengths, self.generation_batch_tokens), run)
        self.stats.seconds["generate"] += time.time() - started
        return outputs

    def _chat_end_ids(self) -> list[int]:
        """Tokens that end an answer in the chat format: end of turn and end of text."""
        if self.chat_format != GEMMA_CHAT:
            config = getattr(self.model.generation_config, "eos_token_id", None)
            listed = [] if config is None else [config] if isinstance(config, int) else config
            ends = sorted({*listed, self.tokenizer.eos_token_id} - {None})
            if not ends:
                raise ValueError(f"{self.name}: no end-of-answer token is known")
            return ends
        end = self._encode(END)
        if len(end) != 1:
            raise ValueError(f"{self.name}: {END} is not one token; chat needs Gemma's format")
        eos = self.tokenizer.eos_token_id
        return end if eos is None else sorted({*end, eos})

    def _greedy_loop(self, input_ids: Any, mask: Any, max_new: int, stop: Sequence[str]) -> Any:
        """Greedy decoding of a left-padded batch with a KV cache; returns prompt + new tokens.

        Gives the same tokens as ``generate(do_sample=False)``: each step takes the most likely
        token, a row ends at the end-of-text token or once its new text contains a stop string
        (later text is cut by :func:`cut_at_stop` either way), and ended rows get padding.
        """
        torch = self.torch
        device = self.input_device
        ids, mask = input_ids.to(device), mask.to(device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        if eos is None:
            eos = self.tokenizer.eos_token_id
        eos_ids = torch.tensor(
            [] if eos is None else [eos] if isinstance(eos, int) else list(eos), device=device
        )
        stops = [item for item in stop if item]
        done = torch.zeros(ids.shape[0], dtype=torch.bool, device=device)
        new: list[Any] = []
        # The decoder plus the output layer on the last position only: the logits of a whole
        # prompt batch would not fit (tokens x vocabulary). Final scaling or soft-capping of
        # logits, which some models add, does not change the most likely token.
        decoder = self.model.get_decoder()
        head = self.model.get_output_embeddings()
        cache = None
        step_ids = ids
        with torch.inference_mode(), self._precision():
            for _ in range(max_new):
                out = decoder(
                    input_ids=step_ids,
                    attention_mask=mask,
                    position_ids=positions,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                token = head(out.last_hidden_state[:, -1]).argmax(-1)
                token = torch.where(done, torch.full_like(token, self.pad_id), token)
                new.append(token)
                done |= torch.isin(token, eos_ids)
                if stops:
                    tail = torch.stack(new[-8:], dim=1).tolist()
                    for row, tokens in enumerate(tail):
                        if not done[row] and any(
                            item in self.tokenizer.decode(tokens) for item in stops
                        ):
                            done[row] = True
                if bool(done.all()):
                    break
                step_ids = token[:, None]
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
                positions = positions[:, -1:] + 1
        return torch.cat([ids, torch.stack(new, dim=1)], dim=1).cpu()

    # ------------------------------------------------------------------ checks

    def check_numerics(self, text: str) -> bool:
        """True if the logits of ``text`` are all finite (fp16 overflows show up here)."""
        torch = self.torch
        ids = torch.tensor([self.prefix + self._encode(text)], device=self.input_device)
        with torch.inference_mode(), self._precision():
            logits = self.model(input_ids=ids, use_cache=False).logits
        return bool(torch.isfinite(logits).all().item())

    def check_padding(
        self, prompts: Sequence[str], tolerance: float = 0.05, top: int = 20
    ) -> dict[str, float]:
        """Compare batched and one-by-one results, for right padding (scoring) and left
        padding (generation), on the ``top`` most likely next tokens. Hybrid models with
        recurrent layers can mishandle padding; if a check fails, that path falls back to
        one sequence per batch."""
        torch = self.torch
        contexts = [self.prefix + self._encode(p) for p in prompts]
        batched = self._next_token_logprobs(contexts)
        saved = self.max_batch_size
        self.max_batch_size = 1
        single = self._next_token_logprobs(contexts)
        self.max_batch_size = saved
        tops = [s.topk(top).indices for s in single]

        def gap(a: Any, b: Any, keep: Any) -> float:
            return float((a[keep] - b[keep]).abs().max())

        right = max(gap(b, s, k) for b, s, k in zip(batched, single, tops, strict=True))

        width = max(len(c) for c in contexts)
        input_ids = torch.full((len(contexts), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(contexts), width), dtype=torch.long)
        for row, ids in enumerate(contexts):
            input_ids[row, width - len(ids) :] = torch.tensor(ids)
            mask[row, width - len(ids) :] = 1
        with torch.inference_mode(), self._precision():
            logits = (
                self.model(
                    input_ids=input_ids.to(self.input_device),
                    attention_mask=mask.to(self.input_device),
                    use_cache=False,
                )
                .logits[:, -1]
                .float()
            )
        left_lp = torch.log_softmax(logits, dim=-1).cpu()
        left = max(gap(left_lp[i], single[i], tops[i]) for i in range(len(contexts)))
        result = {"right_padding_max_diff": right, "left_padding_max_diff": left}
        if right > tolerance:
            self.max_batch_size = 1
            self.stats.notes.append(f"right padding changed scores by {right:.3f}: batch size 1")
        if left > tolerance:
            self.generation_batch_tokens = 1
            self.stats.notes.append(
                f"left padding changed next-token scores by {left:.3f}: generation one by one"
            )
        return result
