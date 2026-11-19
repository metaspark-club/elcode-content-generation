"""Field-local invariants checked before resolving a model citation."""

import unicodedata
from collections.abc import Collection

from content_gen.prompts.blocks.core import records


def has_hidden_chars(text: str) -> bool:
    # Tabs and line feeds survive the prompt wrapper (paragraph breaks are intentional).
    return any(ch not in "\t\n" and unicodedata.category(ch) in {"Cc", "Cf"} for ch in text)


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


def field_errors(
    value: dict[str, object], current_text: str, max_chars: int, aliases: Collection[str]
) -> list[str]:
    errors = []
    seen = {_key(current_text)}
    # The structured schema already enforces exactly three options.
    for index, option in enumerate(records(value["options"]), 1):
        text = str(option["text"])
        if has_hidden_chars(text):
            errors.append(f"Option {index} contains control or invisible formatting characters")
        if len(text) > max_chars:
            errors.append(f"Option {index} exceeds max_chars")
        key = _key(text)
        if not key or key in seen:
            errors.append(f"Option {index} must be nonblank and distinct from the other texts")
        seen.add(key)
        for claim in records(option["claims_used"]):
            if claim["fact_id"] not in aliases or str(claim["text_span"]) not in text:
                errors.append(f"Option {index} needs a rendered fact alias and verbatim span")
    return errors
