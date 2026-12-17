"""Persian (Farsi) text normalization for training and ASR evaluation."""

from __future__ import annotations

import re
import unicodedata

# Unify Arabic character variants to standard Persian equivalents
_ARABIC_TO_PERSIAN = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic Yeh ي -> Persian Yeh ی
        "\u0649": "\u06cc",  # Alef Maksura ى -> Persian Yeh ی
        "\u0643": "\u06a9",  # Arabic Kaf ك -> Persian Kaf ک
        "\u06c0": "\u0647\u0654",  # Heh with Yeh above ۀ -> هٔ (cleaned below for eval)
        "\u0629": "\u0647",  # Teh Marbuta ة -> ه
        "\u0660": "\u06f0",  # Arabic-Indic digits -> Persian digits
        "\u0661": "\u06f1",
        "\u0662": "\u06f2",
        "\u0663": "\u06f3",
        "\u0664": "\u06f4",
        "\u0665": "\u06f5",
        "\u0666": "\u06f6",
        "\u0667": "\u06f7",
        "\u0668": "\u06f8",
        "\u0669": "\u06f9",
        "\u200f": "",  # Right-to-left mark
        "\u200e": "",  # Left-to-right mark
        "\ufeff": "",  # BOM
        "\u00a0": " ",  # Non-breaking space -> space
        "\u0640": "",  # Tatweel / Kashida ـ
    }
)

# Arabic/Persian short vowel diacritics (harakat)
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
# Punctuation stripped during normalized WER/CER evaluation
_EVAL_PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06ff\u200c]", re.UNICODE)
_PERSIAN_PUNCT_RE = re.compile(r"[،؛؟«»ـ….,!?;:\"'()\[\]{}<>/\\|@#$%^&*+=~`-]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_MULTI_ZWNJ_RE = re.compile(r"\u200c+")
_PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06ff]")


def normalize_persian_train(text: str) -> str:
    """Minimal, lossless normalization for training transcripts.

    Preserves punctuation and ZWNJ (`\\u200c`) while standardizing Arabic/Persian
    character variants (`ي`->`ی`, `ك`->`ک`) and cleaning invisible control chars.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ARABIC_TO_PERSIAN)
    # Remove spaces immediately adjacent to ZWNJ, collapse repeated ZWNJ
    text = re.sub(r"\s*\u200c+\s*", "\u200c", text)
    text = _MULTI_ZWNJ_RE.sub("\u200c", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def normalize_persian_eval(text: str) -> str:
    """Standard Persian ASR normalization for fair WER/CER comparison.

    Unifies character variants, strips diacritics and punctuation, turns ZWNJ into
    space (standard practice in Persian ASR benchmarks so `می‌روم` vs `می روم`
    is not penalized as a word error), and collapses whitespace.
    """
    text = normalize_persian_train(text)
    text = _DIACRITICS_RE.sub("", text)
    text = text.replace("\u0623", "\u0627").replace("\u0625", "\u0627")  # أ إ -> ا
    text = text.replace("\u0624", "\u0648").replace("\u0626", "\u06cc")  # ؤ -> و, ئ -> ی
    text = _PERSIAN_PUNCT_RE.sub(" ", text)
    text = _EVAL_PUNCT_RE.sub(" ", text)
    text = text.replace("\u200c", " ")
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def persian_char_ratio(text: str) -> float:
    """Return fraction of non-space characters in the Arabic/Persian Unicode block."""
    non_space = re.sub(r"\s+", "", text)
    if not non_space:
        return 0.0
    persian_chars = len(_PERSIAN_CHAR_RE.findall(non_space))
    return persian_chars / len(non_space)
