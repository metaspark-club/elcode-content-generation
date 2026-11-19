"""Compact field-level gaps and proposed-only values (doc 12 §2.7)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Unpack

from .core import Context, Rendered, RenderInput, RenderOptions, mapping, records, sequence, strings

# Object fields without array indexes still need their property paths grouped.
_OBJECT_FIELDS = (
    "p.constraints.legal",
    "s5.hashtags",
    "s5.pov",
    "s5.style.emoji",
    "s5.tone.dials",
    "s5.tone.extra_dials",
    "s6.layout.grid",
    "s6.layout.hierarchy",
    "s6.graphic_elements",
    "s6.accessibility",
    "voice_anchors",
)
_HARD_KEYS = ("p.constraints.", "s5.claims.", "s5.topics.", "s4.offers", "s4.pricing_policy")


def _empty_paths(value: object, path: str) -> set[str]:
    if value is None or value == "" or value == [] or value == {}:
        return {path}
    if isinstance(value, Mapping):
        return {
            gap
            for key, item in mapping(value).items()
            for gap in _empty_paths(item, path + "." + key)
        }
    if isinstance(value, list):
        return {
            gap
            for index, item in enumerate(sequence(value))
            for gap in _empty_paths(item, f"{path}[{index}]")
        }
    return set()


def _guidance(key: str, paths: set[str]) -> str:
    if key == "s5.vocab.banned":
        return "use only core rules; avoid generic marketing clichés"
    if key == "s4.offers":
        return "do not mention any offer, price or promotion"
    if any(".voc.phrases" in path for path in paths):
        return "do not quote as customer words"
    if key.startswith(("s5.samples", "voice_anchors")):
        return "follow dials and traits only; warn that voice confidence is low"
    if key == "s6.colours" and any(path.endswith(".hex") or path == key for path in paths):
        return "return needs_input for colours rather than guessing"
    if key.startswith(_HARD_KEYS):
        return "be conservative; make no claims beyond the ledger"
    return "do not invent; ask if needed"


def _field_key(ctx: Context, path: str) -> str:
    candidates = [
        key
        for key in (*ctx.fields, *_OBJECT_FIELDS)
        if path == key or path.startswith((key + ".", key + "["))
    ]
    # Without a supplied field, the first array boundary still identifies it.
    return max(candidates, key=len) if candidates else path.split("[", 1)[0]


def _status(ctx: Context, key: str, paths: set[str]) -> str:
    value = ctx.get(key)
    if value is None:
        return "missing"
    if value == "" or value == [] or value == {}:
        return "empty"
    if ctx.is_proposed(key):
        return "proposed only"
    proposed = [path for path in paths if ctx.is_proposed(path)]
    if proposed:
        subfields = sorted(
            {re.sub(r"\[\d+\]", "", path[len(key) :]).lstrip(".") or "entries" for path in proposed}
        )
        detail = ", ".join(subfields[:4])
        if len(subfields) > 4:
            detail += f", +{len(subfields) - 4} more"
        return f"partly proposed ({detail})"
    empty = sorted(
        {
            re.sub(r"\[\d+\]", "", path[len(key) :]).lstrip(".") or "entries"
            for path in paths
            if ctx.get(path) in ("", [], {})
        }
    )
    if empty:
        detail = ", ".join(empty[:4])
        if len(empty) > 4:
            detail += f", +{len(empty) - 4} more"
        return f"partly empty ({detail})"
    # A non-empty value on the explicit gap list still lacks confirmed context.
    return "missing"


def missing_context(inp: RenderInput, **options: Unpack[RenderOptions]) -> Rendered:
    ctx = Context(inp, options)
    gaps = set(strings(ctx.get("missing_context"))) | set(ctx.proposed)
    for key, value in ctx.fields.items():
        gaps.update(_empty_paths(value, key))
    for index, colour in enumerate(records(ctx.get("s6.colours"))):
        if not colour.get("hex"):
            gaps.add(f"s6.colours[{index}].hex")
    grouped: dict[str, set[str]] = {}
    for path in sorted(gaps):
        grouped.setdefault(_field_key(ctx, path), set()).add(path)
    keys = sorted(grouped, key=lambda key: (not key.startswith(_HARD_KEYS), key))
    lines = [
        f"{key}: {_status(ctx, key, grouped[key])} ({_guidance(key, grouped[key])})"
        for key in keys[:12]
    ]
    if len(keys) > 12:
        lines.append(f"+{len(keys) - 12} more fields incomplete")
    return ctx.finish("missing_context", lines or ["none"])
