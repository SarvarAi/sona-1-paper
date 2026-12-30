"""Script detection and orthographic normalization for Uzbek text (plan Section 4.3, step 3).

Uzbek is written in three orthographies that Sona has to handle:

* **Cyrillic** (still widely used; about half of the Ministry corpus by word count).
* **Latin, 1995 alphabet** (current): ``oʻ``, ``gʻ``, ``sh``, ``ch`` and the tutuq belgisi ``ʼ``.
  In real text the two apostrophe-like signs appear as many different characters
  (``'``, `````, ``‘``, ``’``, ``ʻ``, ``ʼ`` ...), which must be normalized.
* **Latin, 2026 alphabet** (Law O'RQ-1184, signed 21 Oct 2026, in force from 22 Apr 2027):
  ``oʻ -> ö``, ``gʻ -> ğ``, ``sh -> ş``, ``ch -> ç``; one apostrophe sign remains (tutuq).

The 2026 conversion functions are **preliminary**: they implement the four letter
substitutions that were verified in Phase 0. The full official spelling rules must be checked
against the text of the law before these functions are used to build T4 training data.
"""

from __future__ import annotations

import re
from typing import Literal

ApostropheStyle = Literal["ascii", "modifier", "typographic"]

#: Characters that are used, correctly or not, for ``oʻ`` / ``gʻ`` and for the tutuq belgisi.
APOSTROPHE_VARIANTS = frozenset(
    "'"  # ' apostrophe
    "`"  # ` grave accent
    "´"  # ´ acute accent
    "‘"  # ‘ left single quotation mark
    "’"  # ’ right single quotation mark
    "‛"  # ‛ single high-reversed-9 quotation mark
    "ʻ"  # ʻ modifier letter turned comma (official for oʻ, gʻ)
    "ʼ"  # ʼ modifier letter apostrophe (official tutuq belgisi)
    "ʽ"  # ʽ modifier letter reversed comma
    "ʹ"  # ʹ modifier letter prime
    "ˈ"  # ˈ modifier letter vertical line
    "′"  # ′ prime
    "ꞌ"  # ꞌ latin small letter saltillo
    "＇"  # ＇ fullwidth apostrophe
)

#: Variants that are only ever letters, never quotation marks.
_LETTER_ONLY_VARIANTS = frozenset("ʻʼʽʹˈꞌ")

#: (sign after o/g, tutuq sign) for each output style.
_STYLE_SIGNS: dict[str, tuple[str, str]] = {
    "ascii": ("'", "'"),
    "modifier": ("ʻ", "ʼ"),
    "typographic": ("‘", "’"),
}

_TURNED_BASES = frozenset("oOgG")


def _is_letter(char: str) -> bool:
    """True for alphabetic characters, excluding apostrophe-like modifier letters."""
    return bool(char) and char.isalpha() and char not in APOSTROPHE_VARIANTS


def normalize_apostrophes(text: str, style: ApostropheStyle = "modifier") -> str:
    """Rewrite every orthographic apostrophe variant in ``text`` to one consistent style.

    * After ``o`` / ``g`` the sign is the diacritic of ``oʻ`` / ``gʻ``.
    * Between two other letters it is the tutuq belgisi (``maʼno``).
    * Signs that act as quotation marks are left unchanged.

    Styles: ``"modifier"`` (official: U+02BB and U+02BC), ``"ascii"`` (``'`` for both) and
    ``"typographic"`` (``‘`` and ``’``).

    Known limits: a plain ``o`` followed by a tutuq is read as ``oʻ`` (extremely rare in
    Uzbek), and a word ending in ``oʻ`` / ``gʻ`` inside single quotation marks may keep its
    original sign.
    """
    if style not in _STYLE_SIGNS:
        raise ValueError(f"Unknown apostrophe style: {style!r}")
    turned, tutuq = _STYLE_SIGNS[style]

    out: list[str] = []
    quote_open = False
    length = len(text)
    for index, char in enumerate(text):
        if char == "\n":
            quote_open = False
        if char not in APOSTROPHE_VARIANTS:
            out.append(char)
            continue

        prev_char = text[index - 1] if index > 0 else ""
        next_char = text[index + 1] if index + 1 < length else ""
        prev_is_letter = _is_letter(prev_char)
        next_is_letter = _is_letter(next_char)
        letter_only = char in _LETTER_ONLY_VARIANTS

        if prev_is_letter and next_is_letter:
            out.append(turned if prev_char in _TURNED_BASES else tutuq)
        elif prev_is_letter:
            # Word-final sign: a diacritic (togʻ), a tutuq, or a closing quotation mark.
            if prev_char in _TURNED_BASES and (letter_only or not quote_open):
                out.append(turned)
            elif letter_only:
                out.append(tutuq)
            else:
                out.append(char)
                quote_open = False
        elif next_is_letter and not letter_only:
            out.append(char)
            quote_open = True
        else:
            out.append(char)
    return "".join(out)


def script_shares(text: str) -> dict[str, float]:
    """Return the share of letters in ``text`` that are Latin, Cyrillic, Arabic or other."""
    counts = {"latin": 0, "cyrillic": 0, "arabic": 0, "other": 0}
    for char in text:
        if not _is_letter(char):
            continue
        code = ord(char)
        if code < 0x0250:  # Basic Latin .. Latin Extended-B
            counts["latin"] += 1
        elif 0x0400 <= code <= 0x052F:
            counts["cyrillic"] += 1
        elif 0x0600 <= code <= 0x06FF or 0x0750 <= code <= 0x077F:
            counts["arabic"] += 1
        else:
            counts["other"] += 1
    total = sum(counts.values())
    if total == 0:
        return dict.fromkeys(counts, 0.0)
    return {name: count / total for name, count in counts.items()}


def detect_script(text: str, threshold: float = 0.9) -> str:
    """Classify ``text`` as ``latin``, ``cyrillic``, ``arabic``, ``mixed`` or ``none``.

    A script wins when at least ``threshold`` of all letters belong to it. ``none`` means
    the text has no letters.
    """
    shares = script_shares(text)
    if not any(shares.values()):
        return "none"
    for name in ("latin", "cyrillic", "arabic"):
        if shares[name] >= threshold:
            return name
    return "mixed"


_TO_2026_RE = re.compile("oʻ|gʻ|sh|ch", re.IGNORECASE)
_TO_2026 = {"oʻ": "ö", "gʻ": "ğ", "sh": "ş", "ch": "ç"}

_FROM_2026_RE = re.compile("[öğşçÖĞŞÇ]")
_FROM_2026 = {"ö": "oʻ", "ğ": "gʻ", "ş": "sh", "ç": "ch"}


def to_latin_2026(text: str, style: ApostropheStyle = "modifier") -> str:
    """Convert current (1995) Uzbek Latin text to the 2026 alphabet. Preliminary.

    ``oʻ -> ö``, ``gʻ -> ğ``, ``sh -> ş``, ``ch -> ç``. A separated ``sʼh`` (as in
    ``Isʼhoq``) is left unchanged. ``style`` sets the sign used for the remaining tutuq.
    """
    text = normalize_apostrophes(text, style="modifier")

    def replace(match: re.Match[str]) -> str:
        source = match.group(0)
        target = _TO_2026[source.lower()]
        return target.upper() if source[0].isupper() else target

    text = _TO_2026_RE.sub(replace, text)
    if style != "modifier":
        text = normalize_apostrophes(text, style=style)
    return text


def from_latin_2026(text: str, style: ApostropheStyle = "modifier") -> str:
    """Convert 2026-alphabet Uzbek Latin text back to the current (1995) alphabet. Preliminary.

    ``ö -> oʻ``, ``ğ -> gʻ``, ``ş -> sh``, ``ç -> ch``. An upper-case ``Ş`` / ``Ç`` becomes
    ``SH`` / ``CH`` inside an all-capitals word and ``Sh`` / ``Ch`` otherwise.
    """
    length = len(text)

    def replace(match: re.Match[str]) -> str:
        source = match.group(0)
        target = _FROM_2026[source.lower()]
        if source.islower():
            return target
        start, end = match.span()
        next_char = text[end] if end < length else ""
        prev_char = text[start - 1] if start > 0 else ""
        if _is_letter(next_char):
            all_caps = next_char.isupper()
        else:
            all_caps = _is_letter(prev_char) and prev_char.isupper()
        return target.upper() if all_caps else target[0].upper() + target[1:]

    text = _FROM_2026_RE.sub(replace, text)
    return normalize_apostrophes(text, style=style)
