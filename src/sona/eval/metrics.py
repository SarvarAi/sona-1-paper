"""Metrics for the evaluation suite (plan Section 7).

Everything here is plain Python except chrF++ and BLEU, which come from sacrebleu (the
reference implementation), so the numbers match what other papers report.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from sona.data.script_norm import normalize_apostrophes


def accuracy(predictions: Sequence, references: Sequence) -> float:
    if len(predictions) != len(references):
        raise ValueError("predictions and references differ in length")
    if not references:
        return float("nan")
    return sum(p == r for p, r in zip(predictions, references, strict=True)) / len(references)


def balanced_accuracy(predictions: Sequence, references: Sequence) -> float:
    """Mean over the classes in the references of the share of that class answered right.

    In multiple choice this takes away the gain of a favourite letter: half of the answers of
    TUMLU-Uzbek are B, so "always B" has 49% accuracy there, and 25% balanced accuracy."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references differ in length")
    if not references:
        return float("nan")
    hits: dict[object, list[int]] = {}
    for p, r in zip(predictions, references, strict=True):
        hits.setdefault(r, []).append(int(p == r))
    return sum(sum(h) / len(h) for h in hits.values()) / len(hits)


def macro_f1(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Unweighted mean of the per-class F1 over the classes that occur in the references."""
    labels = sorted(set(references))
    scores = []
    for label in labels:
        stats = precision_recall_f1(predictions, references, positive=label)
        scores.append(stats["f1"])
    return sum(scores) / len(scores) if scores else float("nan")


def precision_recall_f1(
    predictions: Sequence[str], references: Sequence[str], positive: str | set[str]
) -> dict[str, float]:
    """Precision, recall and F1 for one class, or for a set of classes taken together."""
    wanted = {positive} if isinstance(positive, str) else set(positive)
    tp = sum(p in wanted and r in wanted for p, r in zip(predictions, references, strict=True))
    fp = sum(p in wanted and r not in wanted for p, r in zip(predictions, references, strict=True))
    fn = sum(p not in wanted and r in wanted for p, r in zip(predictions, references, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def fraud_metrics(predictions: Sequence[str], references: Sequence[str]) -> dict[str, float]:
    """T5 metrics (plan Section 7.1): fraud vs the rest, and false alarms on safe messages.

    "Flagged" means fraud or suspicious. The false-positive rate is the share of messages
    labelled safe that the model flags.
    """
    fraud = precision_recall_f1(predictions, references, positive="fraud")
    flagged = precision_recall_f1(predictions, references, positive={"fraud", "suspicious"})
    safe = [p for p, r in zip(predictions, references, strict=True) if r == "safe"]
    false_alarms = sum(p in ("fraud", "suspicious") for p in safe)
    return {
        "fraud_precision": fraud["precision"],
        "fraud_recall": fraud["recall"],
        "fraud_f1": fraud["f1"],
        "flagged_f1": flagged["f1"],
        "safe_false_positive_rate": false_alarms / len(safe) if safe else float("nan"),
        "macro_f1": macro_f1(predictions, references),
        "accuracy": accuracy(predictions, references),
    }


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings (characters)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b))
            )
        previous = current
    return previous[-1]


def character_error_rate(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Corpus CER: total edit distance divided by the total length of the references."""
    errors = sum(_edit_distance(h, r) for h, r in zip(hypotheses, references, strict=True))
    length = sum(len(r) for r in references)
    return errors / length if length else float("nan")


_WORD = re.compile(r"\w+", re.UNICODE)


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, start=1):
            current.append(
                previous[j - 1] + 1 if token_a == token_b else max(previous[j], current[-1])
            )
        previous = current
    return previous[-1]


def rouge_l(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Mean ROUGE-L F1 over pairs, on lower-cased word tokens (\\w+, so Uzbek letters count).

    The usual rouge-score package drops every non-ASCII letter, which would score Uzbek and
    Russian text as empty, so the tokenisation here is Unicode-aware.
    """
    scores = []
    for hypothesis, reference in zip(hypotheses, references, strict=True):
        hyp = _WORD.findall(hypothesis.lower())
        ref = _WORD.findall(reference.lower())
        lcs = _lcs_length(hyp, ref)
        if not lcs:
            scores.append(0.0)
            continue
        precision, recall = lcs / len(hyp), lcs / len(ref)
        scores.append(2 * precision * recall / (precision + recall))
    return sum(scores) / len(scores) if scores else float("nan")


def _for_scoring(texts: Sequence[str], lang: str) -> list[str]:
    """Uzbek apostrophes in one style, so oʻ and o' are not counted as different."""
    if lang != "uz":
        return list(texts)
    return [normalize_apostrophes(text, style="ascii") for text in texts]


def chrf_pp(hypotheses: Sequence[str], references: Sequence[str], lang: str) -> float:
    """Corpus chrF++ (sacrebleu, word order 2), 0 to 100."""
    from sacrebleu.metrics import CHRF

    metric = CHRF(word_order=2)
    return metric.corpus_score(
        _for_scoring(hypotheses, lang), [_for_scoring(references, lang)]
    ).score


def bleu(hypotheses: Sequence[str], references: Sequence[str], lang: str) -> float:
    """Corpus BLEU (sacrebleu defaults, 13a tokenisation), 0 to 100."""
    from sacrebleu.metrics import BLEU

    return (
        BLEU().corpus_score(_for_scoring(hypotheses, lang), [_for_scoring(references, lang)]).score
    )


# A number: digits joined by . , : / (decimals, dates, times), or by a space before a group of
# exactly three digits (thousands: 1 500 000).
_NUMBER = re.compile(r"\d+(?:[.,:/]\d+|[ \u00a0\u202f]\d{3}(?!\d))*")


def _numbers(text: str) -> Counter:
    return Counter(re.sub(r"\D", "", match) for match in _NUMBER.findall(text))


def number_preservation(sources: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Share of the numbers in the sources that appear unchanged in the translations (T2).

    Numbers are compared by their digits only, so 1 500, 1,500 and 1500 match, and so do
    12.05.2026 and 12/05/2026. Sentences without numbers do not count.
    """
    kept = total = 0
    for source, hypothesis in zip(sources, hypotheses, strict=True):
        wanted, found = _numbers(source), _numbers(hypothesis)
        for number, count in wanted.items():
            total += count
            kept += min(count, found[number])
    return kept / total if total else float("nan")


def bits_per_byte(total_nll_nats: float, total_bytes: int) -> float:
    """Language-model loss in bits per UTF-8 byte: comparable across tokenizers."""
    return total_nll_nats / math.log(2) / total_bytes if total_bytes else float("nan")
