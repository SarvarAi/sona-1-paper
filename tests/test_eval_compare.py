"""The row counts must give the same numbers as the metrics of the suite."""

import numpy as np
import pytest

from sona.eval import compare, metrics

HYPS = ["Salom dunyo", "Bugun havo yaxshi", "", "Men uyga ketdim"]
REFS = ["Salom, dunyo!", "Bugun ob-havo juda yaxshi", "Kitob", "Men uyga ketyapman"]


def test_text_metrics_match_the_suite():
    counts = compare.row_counts("chrf_pp", HYPS, REFS, "uz")
    assert compare.score("chrf_pp", counts) == pytest.approx(metrics.chrf_pp(HYPS, REFS, "uz"))
    for name, function in (("cer", metrics.character_error_rate), ("rouge_l", metrics.rouge_l)):
        counts = compare.row_counts(name, HYPS, REFS)
        assert compare.score(name, counts) == pytest.approx(function(HYPS, REFS))


def test_choice_metrics_match_the_suite():
    predictions, references = [0, 1, 1, 2, 3, 1], [0, 1, 2, 2, 1, 1]
    counts = compare.row_counts("acc_letter_balanced", predictions, references)
    assert compare.score("acc_letter_balanced", counts) == pytest.approx(
        metrics.balanced_accuracy(predictions, references)
    )
    counts = compare.row_counts("acc_cloze", predictions, references)
    assert compare.score("acc_cloze", counts) == pytest.approx(
        metrics.accuracy(predictions, references)
    )


def test_fraud_metrics_match_the_suite():
    predictions = ["fraud", "safe", "suspicious", "fraud", "safe"]
    references = ["fraud", "fraud", "safe", "safe", "safe"]
    expected = metrics.fraud_metrics(predictions, references)
    for name in ("fraud_f1", "safe_false_positive_rate"):
        counts = compare.row_counts(name, predictions, references)
        assert compare.score(name, counts) == pytest.approx(expected[name])


def test_interval_is_calibrated():
    """Two equally good models: about 95% of the intervals hold 0. A real gap is found."""
    rng = np.random.default_rng(1)

    def model(truth, quality):
        answers = np.where(rng.random(len(truth)) < quality, truth, 9)
        return compare.row_counts("acc", list(answers), list(truth))

    held = 0
    for _ in range(200):
        truth = rng.integers(0, 4, 300)
        low, high = compare.gap_interval("acc", model(truth, 0.6), model(truth, 0.6), rounds=300)
        held += low <= 0 <= high
    assert 0.90 <= held / 200 <= 0.99
    truth = rng.integers(0, 4, 800)
    low, high = compare.gap_interval("acc", model(truth, 0.6), model(truth, 0.4))
    assert 0 < low < high


def test_unknown_metric_and_unequal_rows_are_errors():
    with pytest.raises(ValueError, match="no row counts"):
        compare.row_counts("bleu", ["a"], ["a"])
    with pytest.raises(ValueError, match="different numbers"):
        compare.gap_interval("acc", np.ones((3, 2)), np.ones((2, 2)))
