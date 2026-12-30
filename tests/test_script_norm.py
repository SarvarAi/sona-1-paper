"""Tests for script detection and orthographic normalization."""

import pytest

from sona.data.script_norm import (
    detect_script,
    from_latin_2026,
    normalize_apostrophes,
    script_shares,
    to_latin_2026,
)

TURNED = "ʻ"  # ʻ
TUTUQ = "ʼ"  # ʼ


@pytest.mark.parametrize("sign", ["'", "`", "´", "‘", "’", "ʻ", "ʼ", "‛", "′"])
def test_o_and_g_signs_are_unified(sign):
    text = f"O{sign}zbekiston tog{sign}lari va bog{sign}"
    expected = f"O{TURNED}zbekiston tog{TURNED}lari va bog{TURNED}"
    assert normalize_apostrophes(text, style="modifier") == expected


@pytest.mark.parametrize("sign", ["'", "`", "‘", "’", "ʻ", "ʼ"])
def test_tutuq_between_letters(sign):
    assert normalize_apostrophes(f"ma{sign}no va sur{sign}at") == f"ma{TUTUQ}no va sur{TUTUQ}at"


def test_styles():
    text = "to‘g‘ri ma’lumot"
    assert normalize_apostrophes(text, style="ascii") == "to'g'ri ma'lumot"
    assert normalize_apostrophes(text, style="typographic") == "to‘g‘ri ma’lumot"
    assert normalize_apostrophes(text, style="modifier") == f"to{TURNED}g{TURNED}ri ma{TUTUQ}lumot"


def test_unknown_style_raises():
    with pytest.raises(ValueError):
        normalize_apostrophes("o'zbek", style="fancy")  # type: ignore[arg-type]


def test_quotation_marks_are_kept():
    text = "U 'katalog' so'zini aytdi."
    assert normalize_apostrophes(text) == f"U 'katalog' so{TURNED}zini aytdi."


def test_separated_s_h_keeps_tutuq():
    assert normalize_apostrophes("Is'hoq") == f"Is{TUTUQ}hoq"


def test_normalization_is_idempotent():
    text = "O'zbekistonda bog' va tog'lar ko`p, ma’naviyat esa muhim."
    once = normalize_apostrophes(text)
    assert normalize_apostrophes(once) == once


def test_text_without_apostrophes_is_unchanged():
    text = "Toshkent shahri katta. Тошкент шаҳри катта. 12345, test!"
    for style in ("ascii", "modifier", "typographic"):
        assert normalize_apostrophes(text, style=style) == text


def test_script_shares_and_detection():
    assert detect_script("O'zbekiston Respublikasi") == "latin"
    assert detect_script("Ўзбекистон Республикаси") == "cyrillic"
    assert detect_script("Ўзбекистон Respublikasi") == "mixed"
    assert detect_script("12345 !!!") == "none"
    shares = script_shares("abc где")
    assert shares["latin"] == pytest.approx(0.5)
    assert shares["cyrillic"] == pytest.approx(0.5)


def test_modifier_letters_do_not_count_as_letters():
    # ʻ and ʼ are Unicode letters, but they must not dilute the script shares.
    assert script_shares(f"o{TURNED}g{TURNED}")["latin"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("O'zbekiston", "Özbekiston"),
        ("g'oya", "ğoya"),
        ("G'ALABA", "ĞALABA"),
        ("shahar", "şahar"),
        ("Shahar", "Şahar"),
        ("SHAHAR", "ŞAHAR"),
        ("choy", "çoy"),
        ("Chirchiq", "Çirçiq"),
        ("TOSH", "TOŞ"),
        ("to'g'ri", "töğri"),
        ("ma'no", f"ma{TUTUQ}no"),
        ("Is'hoq", f"Is{TUTUQ}hoq"),
    ],
)
def test_to_latin_2026(old, new):
    assert to_latin_2026(old) == new


@pytest.mark.parametrize(
    "text",
    [
        "O'zbekiston Respublikasi",
        "Shahar markazida choyxona bor",
        "TOSHKENT SHAHRI",
        "G'ijduvon va Chirchiq",
        "to'g'ri ma'lumot, Is'hoq aka",
        "Qo'shiqchi bog'da",
    ],
)
def test_latin_2026_round_trip(text):
    canonical = normalize_apostrophes(text, style="modifier")
    assert from_latin_2026(to_latin_2026(text)) == canonical


def test_from_latin_2026_ascii_style():
    assert from_latin_2026("Özbekiston şahri, çoy", style="ascii") == "O'zbekiston shahri, choy"
