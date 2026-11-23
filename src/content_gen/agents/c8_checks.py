"""Field-local invariants checked before resolving a model citation."""

from collections.abc import Collection, Mapping

from content_gen.agents.c4_checks import price_tokens
from content_gen.prompts.blocks.core import records
from content_gen.prompts.untrusted import has_hidden_chars as has_hidden_chars


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


def field_errors(
    value: Mapping[str, object], current_text: str, max_chars: int, fact_ids: Collection[str]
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
            if claim["fact_id"] not in fact_ids or str(claim["text_span"]) not in text:
                errors.append(f"Option {index} needs a rendered fact alias and verbatim span")
    return errors


def rewrite_audit_text(caption: str, current_text: str, replacement: str) -> str:
    """Preserve offsets while exempting inherited prices from C6 receipt validation."""
    prefix, _, suffix = caption.partition(current_text)
    proposed = prefix + replacement + suffix
    start = len(prefix)
    original_end = start + len(current_text)
    shift = len(replacement) - len(current_text)
    untouched = {
        (p.start, p.end) if p.end <= start else (p.start + shift, p.end + shift)
        for p in price_tokens(caption)
        if p.end <= start or p.start >= original_end
    }
    # Retokenize the complete proposal. A field edit can change a price across
    # its boundary, even when the original amount lies in the immutable suffix.
    chars = list(proposed)
    for token in price_tokens(proposed):
        if (token.start, token.end) in untouched:
            chars[token.start : token.end] = " " * (token.end - token.start)
    return "".join(chars)
