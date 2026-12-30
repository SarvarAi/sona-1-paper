"""Is the gap between two models on one test real, or could it come from the choice of rows?

Every metric of the suite is a function of sums over the test rows: n-gram counts for chrF++,
edit counts for the character error rate, right answers for accuracy. ``row_counts`` gives the
numbers of each row, ``SCORES`` turns their sums into the metric. ``gap_interval`` draws the
test rows again many times, the same rows for both models (paired bootstrap), and returns the
range that holds 95% of the gaps. It covers the choice of rows only, not other prompts or
another training seed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from sona.eval import metrics

ROUNDS = 1000
CHUNK = 100


def _chrf_counts(hyps: Sequence[str], refs: Sequence[str], lang: str) -> np.ndarray:
    from sacrebleu.metrics import CHRF

    return np.array(
        CHRF(word_order=2)._extract_corpus_statistics(
            metrics._for_scoring(hyps, lang), [metrics._for_scoring(refs, lang)]
        ),
        dtype=float,
    )


def _chrf_score(sums: np.ndarray) -> np.ndarray:
    """chrF++ from summed [hyp, ref, match] counts per n-gram order, as sacrebleu does it."""
    hyp, ref, match = (sums[..., i::3] for i in range(3))
    used = (hyp > 0) & (ref > 0)
    orders = np.maximum(used.sum(-1), 1)
    precision = np.where(used, match / np.maximum(hyp, 1), 0).sum(-1) / orders
    recall = np.where(used, match / np.maximum(ref, 1), 0).sum(-1) / orders
    below = 4 * precision + recall  # beta 2
    return 100 * np.where(below > 0, 5 * precision * recall / np.where(below > 0, below, 1), 0)


def _ratio(sums: np.ndarray) -> np.ndarray:
    return sums[..., 0] / np.maximum(sums[..., 1], 1)


def _class_mean(sums: np.ndarray) -> np.ndarray:
    """Mean over the classes of right / all; a class missing from a draw does not count."""
    right, count = sums[..., 0::2], sums[..., 1::2]
    present = count > 0
    return np.where(present, right / np.maximum(count, 1), 0).sum(-1) / np.maximum(
        present.sum(-1), 1
    )


def _f1(sums: np.ndarray) -> np.ndarray:
    tp, wrong = sums[..., 0], sums[..., 1]
    return 2 * tp / np.maximum(2 * tp + wrong, 1)


#: metric name -> function of the summed counts (last axis), with the scale of the result files
SCORES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "chrf_pp": _chrf_score,
    "cer": _ratio,
    "rouge_l": _ratio,
    "acc": _ratio,
    "acc_cloze": _ratio,
    "acc_letter_balanced": _class_mean,
    "fraud_f1": _f1,
    "safe_false_positive_rate": _ratio,
}


def row_counts(
    metric: str, predictions: Sequence, references: Sequence, lang: str = ""
) -> np.ndarray:
    """One line of counts per test row; their sum goes into ``SCORES[metric]``."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references differ in length")
    pairs = list(zip(predictions, references, strict=True))
    if metric == "chrf_pp":
        return _chrf_counts(predictions, references, lang)
    if metric == "cer":
        rows = [(metrics._edit_distance(p, r), len(r)) for p, r in pairs]
    elif metric == "rouge_l":
        rows = [(metrics.rouge_l([p], [r]), 1) for p, r in pairs]
    elif metric in ("acc", "acc_cloze"):
        rows = [(p == r, 1) for p, r in pairs]
    elif metric == "acc_letter_balanced":
        classes = sorted(set(references))
        rows = [[v for c in classes for v in (p == r == c, r == c)] for p, r in pairs]
    elif metric == "fraud_f1":
        rows = [(p == r == "fraud", (p == "fraud") != (r == "fraud")) for p, r in pairs]
    elif metric == "safe_false_positive_rate":
        rows = [(r == "safe" and p != "safe", r == "safe") for p, r in pairs]
    else:
        raise ValueError(f"no row counts for the metric {metric!r}")
    return np.array(rows, dtype=float)


def score(metric: str, counts: np.ndarray) -> float:
    return float(SCORES[metric](counts.sum(0)))


def gap_interval(
    metric: str,
    ours: np.ndarray,
    theirs: np.ndarray,
    rounds: int = ROUNDS,
    seed: int = 0,
    other_metric: str | None = None,
) -> tuple[float, float]:
    """95% range of ``score(ours) - score(theirs)`` over redrawn test rows (same rows for both).

    ``other_metric`` is the metric of ``theirs`` when it is not ``metric``."""
    if len(ours) != len(theirs):
        raise ValueError("the two models have different numbers of rows")
    rng = np.random.default_rng(seed)
    n = len(ours)
    gaps = []
    for start in range(0, rounds, CHUNK):
        times = rng.multinomial(n, np.full(n, 1 / n), size=min(CHUNK, rounds - start))
        gaps.append(SCORES[metric](times @ ours) - SCORES[other_metric or metric](times @ theirs))
    low, high = np.percentile(np.concatenate(gaps), [2.5, 97.5])
    return float(low), float(high)
