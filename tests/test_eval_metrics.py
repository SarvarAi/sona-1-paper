"""Tests for the evaluation metrics (plan Section 7)."""

from __future__ import annotations

import math

import pytest

from sona.eval import metrics


def test_accuracy_and_length_check():
    assert metrics.accuracy([1, 2, 3, 4], [1, 2, 0, 4]) == 0.75
    assert math.isnan(metrics.accuracy([], []))
    with pytest.raises(ValueError):
        metrics.accuracy([1], [1, 2])


def test_macro_f1_averages_reference_classes():
    predictions = ["a", "a", "b", "b"]
    references = ["a", "b", "b", "b"]
    # a: precision 1/2, recall 1/1 -> 2/3; b: precision 1, recall 2/3 -> 0.8
    assert metrics.macro_f1(predictions, references) == pytest.approx((2 / 3 + 0.8) / 2)


def test_precision_recall_f1_for_a_set_of_classes():
    stats = metrics.precision_recall_f1(
        ["x", "y", "z", "z"], ["x", "z", "y", "z"], positive={"x", "y"}
    )
    # x on x is a hit, y on a z a false positive, z on a y a false negative
    assert (stats["tp"], stats["fp"], stats["fn"]) == (1, 1, 1)
    assert stats["f1"] == pytest.approx(0.5)


def test_fraud_metrics_counts_false_alarms_on_safe_messages():
    references = ["fraud", "fraud", "suspicious", "safe", "safe", "safe", "safe"]
    predictions = ["fraud", "safe", "fraud", "suspicious", "safe", "safe", "safe"]
    result = metrics.fraud_metrics(predictions, references)
    assert result["fraud_precision"] == pytest.approx(1 / 2)
    assert result["fraud_recall"] == pytest.approx(1 / 2)
    assert result["safe_false_positive_rate"] == pytest.approx(1 / 4)
    # flagged: references fraud/suspicious at 0,1,2; predictions flag 0,2,3
    assert result["flagged_f1"] == pytest.approx(2 / 3)
    assert result["accuracy"] == pytest.approx(4 / 7)


def test_character_error_rate_on_script_conversion():
    assert metrics.character_error_rate(["oʻzbek"], ["oʻzbek"]) == 0.0
    # one substitution in a 6-character reference
    assert metrics.character_error_rate(["ozbek!"], ["oʻzbek"]) == pytest.approx(2 / 6)
    assert metrics.character_error_rate(["шахар"], ["шаҳар"]) == pytest.approx(1 / 5)
    assert metrics.character_error_rate(["", "ab"], ["abc", "ab"]) == pytest.approx(3 / 5)


def test_rouge_l_keeps_uzbek_and_cyrillic_letters():
    assert metrics.rouge_l(["Toshkentda yangi maktab ochildi"], ["Toshkentda maktab ochildi"]) == (
        pytest.approx(2 * 1.0 * 0.75 / 1.75)
    )
    assert metrics.rouge_l(["Тошкентда мактаб очилди"], ["Тошкентда мактаб очилди"]) == 1.0
    assert metrics.rouge_l(["boshqa matn"], ["Toshkentda maktab"]) == 0.0


def test_chrf_treats_apostrophe_variants_as_one_letter():
    reference = ["Oʻzbekiston maʼnaviyati va gʻoyalari haqida yangi kitob chiqdi"]
    ascii_hypothesis = ["O'zbekiston ma'naviyati va g'oyalari haqida yangi kitob chiqdi"]
    assert metrics.chrf_pp(ascii_hypothesis, reference, lang="uz") == pytest.approx(100.0)
    assert metrics.chrf_pp(ascii_hypothesis, reference, lang="ru") < 100.0
    assert metrics.bleu(ascii_hypothesis, reference, lang="uz") == pytest.approx(100.0)


def test_number_preservation():
    sources = ["Narxi 1 500 soʻm, 12.05.2026 dan", "Raqamsiz gap", "3 ta va 3 ta"]
    hypotheses = ["Цена 1500 сум, с 12.05.2026", "Без чисел", "3 штуки"]
    # 1500 kept, 12052026 kept, the second 3 lost; the sentence without numbers is skipped
    assert metrics.number_preservation(sources, hypotheses) == pytest.approx(3 / 4)
    assert math.isnan(metrics.number_preservation(["yoʻq"], ["нет"]))


def test_bits_per_byte():
    assert metrics.bits_per_byte(math.log(2) * 8, 8) == pytest.approx(1.0)
    assert math.isnan(metrics.bits_per_byte(1.0, 0))


def test_balanced_accuracy_takes_away_a_favourite_answer():
    references = [1] * 50 + [0] * 20 + [2] * 15 + [3] * 15
    always_b = [1] * 100
    assert metrics.accuracy(always_b, references) == 0.5
    assert metrics.balanced_accuracy(always_b, references) == 0.25
    assert metrics.balanced_accuracy(references, references) == 1.0
    with pytest.raises(ValueError):
        metrics.balanced_accuracy([1], [1, 2])
