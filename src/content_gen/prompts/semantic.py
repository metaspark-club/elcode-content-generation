"""Pure, reusable semantic guards for model-produced objects (doc 12 §3.2-3.4)."""

import re
import unicodedata
from collections.abc import Collection, Iterable, Mapping

_ENGLISH_FUNCTION_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "to",
        "with",
        "without",
        "about",
        "after",
        "before",
        "between",
        "during",
        "over",
        "under",
        "through",
        "up",
        "down",
        "out",
        "off",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "can",
        "could",
        "should",
        "may",
        "might",
        "must",
        "i",
        "you",
        "he",
        "she",
        "it",
        "we",
        "they",
        "this",
        "that",
        "these",
        "those",
    ]
)
_WORDS = re.compile(r"[^\W\d_]+")
_SOCIAL_TOKENS = re.compile(r"https?://\S+|www\.\S+|[@#]\w+", re.IGNORECASE)


def unknown_ids(found: Iterable[str], allowed: Collection[str], *, label: str) -> list[str]:
    """Reject references outside the supplied snapshot/bundle."""
    return [f"Unknown {label[:80]} {value[:80]!r}" for value in found if value not in allowed]


def unknown_fact_ids(cited: Iterable[str], ledger: Collection[str]) -> list[str]:
    """Reject citations absent from the confirmed public ledger."""
    return unknown_ids(cited, ledger, label="fact_id")


def over_limits(fields: Mapping[str, str], limits: Mapping[str, int]) -> list[str]:
    """Count Unicode characters, not encoded bytes; unconfigured fields are ignored."""
    return [
        f"Field {name[:80]!r} exceeds limit {limits[name]} ({len(text)} characters): {text[:80]!r}"
        for name, text in fields.items()
        if name in limits and len(text) > limits[name]
    ]


def banned_items(texts: Mapping[str, str], banned: Iterable[str]) -> list[str]:
    """Match NFC-normalized whole words/phrases with Unicode word boundaries."""
    normalized_banned = (unicodedata.normalize("NFC", item) for item in banned)
    patterns = [
        (item, re.compile(r"(?<!\w)" + re.escape(item) + r"(?!\w)", re.IGNORECASE))
        for item in normalized_banned
        if item
    ]
    return [
        f"Field {name[:80]!r} contains banned item {item[:80]!r}"
        for name, text in texts.items()
        for item, pattern in patterns
        if pattern.search(unicodedata.normalize("NFC", text))
    ]


def not_english(texts: Mapping[str, str]) -> list[str]:
    """Release-1 heuristic, not language identification: short texts always pass.

    For 4+ words, reject >20% non-Latin letters. For 8+ words, also require
    at least 8% common English function words. Latin accents are allowed.
    URLs, @mentions and #hashtags are excluded from word and letter counts.
    """
    errors: list[str] = []
    for name, text in texts.items():
        prose = _SOCIAL_TOKENS.sub(" ", text)
        words = _WORDS.findall(prose.casefold())
        if len(words) < 4:
            continue
        letters = [letter for letter in prose if letter.isalpha()]
        non_latin = sum("LATIN" not in unicodedata.name(letter, "") for letter in letters)
        function_words = sum(word in _ENGLISH_FUNCTION_WORDS for word in words)
        if (letters and non_latin / len(letters) > 0.2) or (
            len(words) >= 8 and function_words / len(words) < 0.08
        ):
            errors.append(f"Field {name[:80]!r} is not English: {text[:80]!r}")
    return errors


def combine(*error_lists: list[str]) -> list[str]:
    """Join independent guards' errors in order for a semantic callable."""
    return [error for errors in error_lists for error in errors]
