"""Doc 12 V4: keep the headline and reject unsupported claims in poster alt text."""

import re
from collections.abc import Sequence
from string import punctuation

from content_gen.agents.v0_checks import _collapse, _numbers, _offers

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
    sources = (*poster_text, draft)
    numbers = {number for text in sources for number in _numbers(text)}
    offers = {offer for text in sources for offer in _offers(text)}
    for number in sorted(_numbers(alt) - numbers):
        errors.append(f"New number: {number}")
    for offer in sorted(_offers(alt) - offers):
        errors.append(f"New offer word: {offer}")
    if folded.startswith(_OPENERS):
        errors.append("Describe the poster without a generic opener.")
    if _HEX.search(alt):
        errors.append("Remove hex colour codes.")
    return errors


def fallback_alt_text(headline: str, draft: str) -> str:
    end = "" if headline.rstrip()[-1:] in ".!?…" else "."
    with_draft = f'{draft.rstrip(".")}. Text: "{headline}"{end}'
    if len(with_draft) <= _LIMIT and not (
        _collapse(draft).casefold().startswith(_OPENERS) or _HEX.search(draft)
    ):
        return with_draft
    prefix = 'Poster with the text "'
    with_headline = f'{prefix}{headline}"{end}'
    if len(with_headline) <= _LIMIT:
        return with_headline
    suffix = '…".'
    room = _LIMIT - len(prefix) - len(suffix)
    clipped = headline[:room]
    if not headline[room].isspace() and not clipped[-1].isspace():
        # Drop a partial final word, unless even the first word needs clipping.
        clipped = re.sub(r"\s+\S+$", "", clipped)
    return prefix + clipped.rstrip() + suffix
