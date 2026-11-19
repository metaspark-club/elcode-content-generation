"""Known gaps and proposed-only values (doc 12 §2.7)."""

from __future__ import annotations

from collections.abc import Mapping

from .core import Context, Rendered, RenderInput, mapping, records, sequence, strings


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


def _guidance(key: str) -> str:
    if key.startswith("s5.vocab.banned"):
        return "use only core rules; avoid generic marketing clichés"
    if key.startswith("s4.offers"):
        return "do not mention any offer, price or promotion"
    if ".voc.phrases" in key:
        return "do not quote as customer words"
    if key.startswith("s5.samples") or key.startswith("voice_anchors"):
        return "follow dials and traits only; warn that voice confidence is low"
    if key.startswith("s6.colours") and (key.endswith(".hex") or key == "s6.colours"):
        return "return needs_input for colours rather than guessing"
    if key.startswith(("p.constraints.", "s5.claims.forbidden", "s5.topics.avoid")):
        return "be conservative; make no claims beyond the ledger"
    return "do not invent; ask if needed"


def missing_context(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    gaps = set(strings(ctx.get("missing_context"))) | set(ctx.proposed)
    for key, value in ctx.fields.items():
        gaps.update(_empty_paths(value, key))
    for index, colour in enumerate(records(ctx.get("s6.colours"))):
        if not colour.get("hex"):
            gaps.add(f"s6.colours[{index}].hex")
    lines = []
    for key in sorted(gaps):
        value = ctx.get(key)
        if value is None:
            state = "missing"
        elif value == "" or value == [] or value == {}:
            state = "empty"
        elif ctx.is_proposed(key):
            state = "proposed only"
        else:
            # The projection may flag a non-empty value needing clarification,
            # for example the source's 'modular software and attractions' typo.
            state = "missing confirmation"
        lines.append(f"{key}: {state} ({_guidance(key)})")
    return ctx.finish("missing_context", lines or ["none"])
