"""Convert the downloaded public benchmarks to common eval formats (plan Sections 4.6, 7.1).

Every benchmark becomes JSON Lines in one of two shapes, so the eval runner needs one
loader per shape instead of one per benchmark:

* multiple choice: ``{"id", "question", "choices": [...], "answer": <index>, "subject",
  "context", "meta"}`` (``context`` is the passage of a reading-comprehension item),
* classification: ``{"id", "text", "label", "meta"}``; the label list is in the manifest.

Texts are copied exactly as published: nothing is normalized here, so a score stays
comparable with scores other people report on the same benchmark. Rows that cannot be used
(an empty question or option, an answer outside the options) are dropped and counted.

A benchmark that ships no dev split gets one carved out here with a fixed seed, because
prompts must never be tuned on test items. The carve-out is recorded in the manifest.
"""

from __future__ import annotations

import ast
import csv
import json
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

LETTERS = "ABCDEFGH"


@dataclass
class EvalFile:
    """One file of an eval set together with what the manifest records about it."""

    set: str
    split: str
    kind: str  # "mcq" or "classification" (other parts of the eval add their own kinds)
    rows: list[dict[str, Any]]
    decontam_fields: list[str]
    source: str
    language: str
    labels: list[str] | None = None
    dropped: int = 0
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def path(self) -> str:
        return f"benchmarks/{self.set}.{self.split}.jsonl"


# --------------------------------------------------------------------------- helpers


def _parquet(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _as_list(value: Any) -> list[str]:
    """Return a list of options from a list or from its printed form (``"['a', 'b']"``)."""
    if isinstance(value, str):
        value = ast.literal_eval(value)
    return [str(item) for item in value]


def _answer_index(value: Any, *, one_based: bool = False) -> int:
    """Read an answer given as a letter (``"B"``), a digit string or a number."""
    if isinstance(value, str):
        value = value.strip()
        if len(value) == 1 and value.upper() in LETTERS:
            return LETTERS.index(value.upper())
        value = int(value)
    return int(value) - (1 if one_based else 0)


def mcq_rows(
    set_name: str,
    split: str,
    items: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Validate multiple-choice items and give them ids. Returns the rows and the drops."""
    rows: list[dict[str, Any]] = []
    dropped = 0
    for index, item in enumerate(items):
        question = (item.get("question") or "").strip()
        choices = [choice.strip() for choice in item["choices"]]
        answer = item["answer"]
        if not question or len(choices) < 2 or any(not c for c in choices):
            dropped += 1
            continue
        if not 0 <= answer < len(choices):
            dropped += 1
            continue
        rows.append(
            {
                "id": f"{set_name}:{split}:{index}",
                "question": item["question"],
                "choices": item["choices"],
                "answer": answer,
                "subject": item.get("subject"),
                "context": item.get("context"),
                "meta": item.get("meta") or {},
            }
        )
    return rows, dropped


def classification_rows(
    set_name: str, split: str, items: Iterable[tuple[int, str, str]]
) -> list[dict[str, Any]]:
    """Build classification rows from ``(original index, text, label)``."""
    return [
        {"id": f"{set_name}:{split}:{index}", "text": text, "label": label, "meta": {}}
        for index, text, label in items
    ]


def stratified_split(labels: Sequence[str], sizes: Sequence[int], seed: int) -> list[list[int]]:
    """Split item positions into parts of the given sizes plus the rest, label by label.

    Each part gets, from every label, a share in proportion to the label's frequency (at
    least one item when the label has enough of them). The result is deterministic for a
    given order of ``labels`` and seed. Returns ``len(sizes) + 1`` sorted position lists; the
    last one holds what is left.
    """
    rng = random.Random(seed)
    by_label: dict[str, list[int]] = defaultdict(list)
    for position, label in enumerate(labels):
        by_label[label].append(position)
    total = len(labels)
    parts: list[list[int]] = [[] for _ in range(len(sizes) + 1)]
    for label in sorted(by_label):
        positions = by_label[label]
        rng.shuffle(positions)
        start = 0
        for part, size in enumerate(sizes):
            take = max(1, round(size * len(positions) / total))
            take = min(take, len(positions) - start)
            parts[part].extend(positions[start : start + take])
            start += take
        parts[-1].extend(positions[start:])
    return [sorted(part) for part in parts]


# --------------------------------------------------------------------------- loaders


def load_uzlib(raw: Path) -> list[EvalFile]:
    items = []
    for path in sorted((raw / "data").glob("*.parquet")):
        for row in _parquet(path):
            items.append(
                {
                    "question": row["question"],
                    "choices": [row[f"option_{letter}"] for letter in "abcd"],
                    "answer": _answer_index(row["answer"]),
                    "subject": row["type"],
                    "meta": {"native_id": row["id"]},
                }
            )
    rows, dropped = mcq_rows("uzlib", "test", items)
    return [
        EvalFile("uzlib", "test", "mcq", rows, ["question"], "bench-uzlib", "uz", dropped=dropped)
    ]


def load_tumlu(raw: Path) -> list[EvalFile]:
    files = []
    for split in ("test", "dev"):
        items = [
            {
                "question": row["question"],
                "choices": _as_list(row["choices"]),
                "answer": _answer_index(row["answer"]),
                "subject": row["subject"],
                "meta": {"cot": row["CoT"]} if row.get("CoT") else {},
            }
            for row in _parquet(raw / "uzbek" / f"{split}-00000-of-00001.parquet")
        ]
        rows, dropped = mcq_rows("tumlu_uz", split, items)
        files.append(
            EvalFile(
                "tumlu_uz", split, "mcq", rows, ["question"], "bench-tumlu-uzbek", "uz",
                dropped=dropped,
            )
        )  # fmt: skip
    return files


def load_mmlu_uz(raw: Path) -> list[EvalFile]:
    files = []
    for split in ("test", "dev"):
        items = [
            {
                "question": row["question"],
                "choices": [row[f"option_{letter}"] for letter in "abcd"],
                "answer": _answer_index(row["answer"]),
                "subject": row["subject"],
                "meta": {"native_id": row["sample_id"], "category": row["subject_category"]},
            }
            for row in _parquet(raw / "data" / f"{split}-00000-of-00001.parquet")
        ]
        rows, dropped = mcq_rows("mmlu_uz", split, items)
        files.append(
            EvalFile(
                "mmlu_uz", split, "mcq", rows, ["question"], "bench-mmlu-uz", "uz",
                dropped=dropped,
            )
        )  # fmt: skip
    return files


def load_mmlu_en(raw: Path) -> list[EvalFile]:
    files = []
    for split, source_split in (("test", "test"), ("dev", "dev"), ("val", "validation")):
        items = [
            {
                "question": row["question"],
                "choices": _as_list(row["choices"]),
                "answer": _answer_index(row["answer"]),
                "subject": row["subject"],
            }
            for row in _parquet(raw / "all" / f"{source_split}-00000-of-00001.parquet")
        ]
        rows, dropped = mcq_rows("mmlu_en", split, items)
        files.append(
            EvalFile(
                "mmlu_en", split, "mcq", rows, ["question"], "bench-mmlu-en", "en",
                dropped=dropped,
            )
        )  # fmt: skip
    return files


def load_rummlu(raw: Path) -> list[EvalFile]:
    files = []
    for split, source_split in (("test", "test"), ("dev", "train")):
        items = []
        for row in _jsonl(raw / "data" / "rummlu" / f"{source_split}.jsonl"):
            inputs = row["inputs"]
            items.append(
                {
                    "question": inputs["text"],
                    "choices": [inputs[f"option_{letter}"] for letter in "abcd"],
                    "answer": _answer_index(row["outputs"]),
                    "subject": row["meta"]["domain"],
                    "meta": {"native_id": row["meta"]["id"], "subject_ru": inputs["subject"]},
                }
            )
        rows, dropped = mcq_rows("rummlu", split, items)
        files.append(
            EvalFile(
                "rummlu", split, "mcq", rows, ["question"], "bench-mera-ru", "ru",
                dropped=dropped,
                notes="ruMMLU from MERA; the public test file has answers.",
            )
        )  # fmt: skip
    return files


_BELEBELE = {"uz": "uzn_Latn", "ru": "rus_Cyrl", "en": "eng_Latn"}


def load_belebele(raw: Path) -> list[EvalFile]:
    files = []
    for lang, code in _BELEBELE.items():
        items = [
            {
                "question": row["question"],
                "choices": [row[f"mc_answer{number}"] for number in "1234"],
                "answer": _answer_index(row["correct_answer_num"], one_based=True),
                "context": row["flores_passage"],
                "meta": {"link": row["link"], "question_number": row["question_number"]},
            }
            for row in _jsonl(raw / "data" / f"{code}.jsonl")
        ]
        rows, dropped = mcq_rows(f"belebele_{lang}", "test", items)
        files.append(
            EvalFile(
                f"belebele_{lang}", "test", "mcq", rows, ["context", "question"],
                "bench-belebele-uz", lang, dropped=dropped,
                notes="The passages are FLORES-200 passages.",
            )
        )  # fmt: skip
    return files


def load_include(raw: Path) -> list[EvalFile]:
    files = []
    for lang, folder in (("uz", "Uzbek"), ("ru", "Russian")):
        for split, source_split in (("test", "test"), ("dev", "validation")):
            items = [
                {
                    "question": row["question"],
                    "choices": [row[f"option_{letter}"] for letter in "abcd"],
                    "answer": _answer_index(row["answer"]),
                    "subject": row["subject"],
                    "meta": {
                        "domain": row["domain"],
                        "country": row["country"],
                        "regional_feature": row["regional_feature"],
                        "level": row["level"],
                    },
                }
                for row in _parquet(raw / folder / f"{source_split}-00000-of-00001.parquet")
            ]
            rows, dropped = mcq_rows(f"include_{lang}", split, items)
            files.append(
                EvalFile(
                    f"include_{lang}", split, "mcq", rows, ["question"], "bench-include-uz",
                    lang, dropped=dropped,
                )
            )  # fmt: skip
    return files


def load_sib200(raw: Path) -> list[EvalFile]:
    files = []
    for lang, code in _BELEBELE.items():
        folder = raw / "data" / code
        labels = [
            line.strip()
            for line in (folder / "labels.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for split in ("test", "dev", "train"):
            with (folder / f"{split}.tsv").open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
                items = [(int(row["index_id"]), row["text"], row["category"]) for row in reader]
            files.append(
                EvalFile(
                    f"sib200_{lang}", split, "classification",
                    classification_rows(f"sib200_{lang}", split, items),
                    ["text"], "bench-sib200-uz", lang, labels=labels,
                    notes="The sentences are FLORES-200 sentences.",
                )
            )  # fmt: skip
    return files


def load_sentiment(raw: Path, *, seed: int, dev_size: int) -> list[EvalFile]:
    table = _parquet(raw / "data" / "train-00000-of-00001.parquet")
    names = {"0": "negative", "1": "positive"}
    labels = [names[str(row["label"])] for row in table]
    dev, test = stratified_split(labels, [dev_size], seed)
    note = (
        f"The benchmark ships one split of {len(table)} items. {len(dev)} of them were set "
        "aside as dev with a fixed seed, so test is slightly smaller than the set other "
        "people report on."
    )
    return [
        EvalFile(
            "sentiment", split, "classification",
            classification_rows(
                "sentiment", split, [(i, table[i]["text"], labels[i]) for i in positions]
            ),
            ["text"], "bench-sentiment", "uz", labels=["negative", "positive"], notes=note,
        )
        for split, positions in (("test", test), ("dev", dev))
    ]  # fmt: skip


def load_news_topic(raw: Path, *, seed: int, dev_size: int, subset_size: int) -> list[EvalFile]:
    table = _parquet(raw / "data" / "train-00000-of-00001.parquet")
    labels = [row["class"] for row in table]
    dev, test = stratified_split(labels, [dev_size], seed)
    subset_positions, _ = stratified_split([labels[i] for i in test], [subset_size], seed + 1)
    subset = [test[position] for position in subset_positions]
    label_list = sorted(set(labels))
    note = (
        f"The benchmark ships one split of {len(table)} items. {len(dev)} were set aside as "
        f"dev with a fixed seed. 'test{subset_size // 1000}k' is a fixed sample of test with "
        "the same class shares; it is the set scored for every model version, because "
        "scoring all of test costs hours of GPU time."
    )
    files = []
    for split, positions in (
        ("test", test),
        (f"test{subset_size // 1000}k", subset),
        ("dev", dev),
    ):
        files.append(
            EvalFile(
                "news_topic", split, "classification",
                classification_rows(
                    "news_topic", split, [(i, table[i]["text"], labels[i]) for i in positions]
                ),
                ["text"], "bench-news-topic", "uz", labels=label_list, notes=note,
            )
        )  # fmt: skip
    return files


_FLORES_LANGS = {"uz": "uzn_Latn", "ru": "rus_Cyrl", "en": "eng_Latn"}


def load_flores200(raw: Path) -> list[EvalFile]:
    """Read the Uzbek, Russian and English sides of FLORES-200 straight from the archive.

    Nothing is unpacked to disk: only the six named members are read. A row holds the same
    sentence in the three languages (``{"id", "uz", "ru", "en", "meta"}``), so one file
    serves every translation direction.
    """
    import tarfile

    files = []
    with tarfile.open(raw / "flores200_dataset.tar.gz", "r:gz") as archive:

        def lines(name: str) -> list[str]:
            member = archive.extractfile(f"./flores200_dataset/{name}")
            if member is None:
                raise FileNotFoundError(name)
            return member.read().decode("utf-8").splitlines()

        for split in ("devtest", "dev"):
            sides = {lang: lines(f"{split}/{code}.{split}") for lang, code in _FLORES_LANGS.items()}
            header, *meta_lines = lines(f"metadata_{split}.tsv")
            columns = header.split("\t")
            counts = {len(side) for side in sides.values()} | {len(meta_lines)}
            if len(counts) != 1:
                raise ValueError(f"FLORES-200 {split}: the files have different lengths {counts}")
            rows = []
            for index, meta_line in enumerate(meta_lines):
                meta = dict(zip(columns, meta_line.split("\t"), strict=False))
                rows.append(
                    {
                        "id": f"flores200:{split}:{index}",
                        **{lang: side[index] for lang, side in sides.items()},
                        "meta": meta,
                    }
                )
            files.append(
                EvalFile(
                    "flores200", split, "parallel", rows, list(_FLORES_LANGS), "bench-flores200",
                    "uz,ru,en",
                    notes=(
                        "Original FLORES-200 release. It stands in for FLORES+ (gated), the "
                        "maintained version of the same sentences."
                    ),
                    extra={"languages": list(_FLORES_LANGS)},
                )
            )  # fmt: skip
    return files


Loader = Callable[..., list[EvalFile]]

#: Benchmark name in the eval config -> (raw source id, loader).
LOADERS: dict[str, tuple[str, Loader]] = {
    "uzlib": ("bench-uzlib", load_uzlib),
    "tumlu_uz": ("bench-tumlu-uzbek", load_tumlu),
    "mmlu_uz": ("bench-mmlu-uz", load_mmlu_uz),
    "mmlu_en": ("bench-mmlu-en", load_mmlu_en),
    "rummlu": ("bench-mera-ru", load_rummlu),
    "belebele": ("bench-belebele-uz", load_belebele),
    "include": ("bench-include-uz", load_include),
    "sib200": ("bench-sib200-uz", load_sib200),
    "flores200": ("bench-flores200", load_flores200),
    "sentiment": ("bench-sentiment", load_sentiment),
    "news_topic": ("bench-news-topic", load_news_topic),
}


def build_benchmarks(raw_dir: Path, benchmarks: dict[str, dict[str, Any] | None]) -> list[EvalFile]:
    """Load every benchmark named in the config. Values are keyword options of the loader."""
    files: list[EvalFile] = []
    for name, options in benchmarks.items():
        if name not in LOADERS:
            raise ValueError(f"Unknown benchmark: {name!r}")
        source_id, loader = LOADERS[name]
        files.extend(loader(raw_dir / source_id / "files", **(options or {})))
    return files
