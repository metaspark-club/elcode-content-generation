"""Doc 12 V4: keep the headline and reject unsupported claims in poster alt text."""

import re
from collections.abc import Sequence
from string import punctuation

from content_gen.agents.c4_checks import offer_terms
from content_gen.agents.v0_checks import _collapse, _numbers
from content_gen.prompts.untrusted import has_hidden_chars

_LIMIT = 125
_OPENERS = ("image of", "picture of", "poster of", "graphic of", "photo of", "an image")
_HEX = re.compile(r"#[0-9a-fA-F]{3,6}")


def alt_text_errors(
    alt: str, poster_text: Sequence[str], draft: str, brand_names: Sequence[str]
) -> list[str]:
    """Brand spelling is supplied by the prompt glossary, not a source of approved claims."""
    folded = _collapse(alt).casefold()
    headline = _collapse(poster_text[0]).casefold() if poster_text else ""
    required = headline.rstrip(punctuation + "…") or headline
    errors: list[str] = []
    if not required or required not in folded:
        errors.append("The poster headline is missing.")
    if has_hidden_chars(alt):
        errors.append("Remove control or invisible characters.")
    return errors + description_errors(alt, poster_text, draft)


def description_errors(alt: str, poster_text: Sequence[str], draft: str) -> list[str]:
    errors: list[str] = []
    folded = _collapse(alt).casefold()
    if not folded:
        errors.append("Describe what is visible on the poster.")
    sources = (*poster_text, draft)
    numbers = {number for text in sources for number in _numbers(text)}
    offers = {offer for text in sources for offer in offer_terms(text)}
    for number in sorted(_numbers(alt) - numbers):
        errors.append(f"New number: {number}")
    for offer in sorted(offer_terms(alt) - offers):
        errors.append(f"New offer word: {offer}")
    if folded.startswith(_OPENERS):
        errors.append("Describe the poster without a generic opener.")
    if _HEX.search(alt):
        errors.append("Remove hex colour codes.")
    return errors


def _text_label(headline: str) -> str:
    end = "" if headline.rstrip()[-1:] in ".!?…" else "."
    return f'Text: "{headline}"{end}'


def description_limit(headline: str) -> int:
    return max(1, _LIMIT - len(_text_label(headline)) - len(". "))


def compose_alt_text(headline: str, description: str) -> str:
    description = description.strip()
    if headline in description and len(description) <= _LIMIT:
        return description
    stop = "" if description.endswith((".", "!", "?", "…")) else "."
    combined = f"{description}{stop} {_text_label(headline)}"
    if description and len(combined) <= _LIMIT:
        return combined
    # A truncated description could lose a qualifier.
    return _headline_only(headline)


def fallback_alt_text(headline: str, draft: str) -> str:
    if (
        _collapse(draft).casefold().startswith(_OPENERS)
        or _HEX.search(draft)
        or has_hidden_chars(draft)
    ):
        return _headline_only(headline)
    return compose_alt_text(headline, draft)


def _headline_only(headline: str) -> str:
    prefix = 'Poster with the text "'
    end = "" if headline.rstrip()[-1:] in ".!?…" else "."
    with_headline = f'{prefix}{headline}"{end}'
    if len(with_headline) <= _LIMIT:
        return with_headline
    if len(headline) <= _LIMIT:
        return headline
    suffix = '…".'
    room = _LIMIT - len(prefix) - len(suffix)
    clipped = headline[:room]
    if not headline[room].isspace() and not clipped[-1].isspace():
        # Drop a partial final word, unless even the first word needs clipping.
        clipped = re.sub(r"\s+\S+$", "", clipped)
    return prefix + clipped.rstrip() + suffix
