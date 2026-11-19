"""Shared deterministic formatting and runtime guards for block renderer v1."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from html import escape
from types import MappingProxyType
from typing import cast

VERSION = "1.0.0"
_PROPOSED = "\x00proposed\x00"


@dataclass(frozen=True)
class Selection:
    segment_id: str | None = None
    pillar_id: str | None = None
    campaign_id: str | None = None
    platform: str = "instagram"
    brief: str = ""
    fact_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class RenderInput:
    """A validated snapshot; no retrieval, mutation or model calls occur here."""

    snapshot: Mapping[str, object]
    selection: Selection

    def __post_init__(self) -> None:
        check_selection(self)


@dataclass(frozen=True)
class Rendered:
    name: str
    version: str
    text: str
    aliases: Mapping[str, str]


Renderer = Callable[[RenderInput], Rendered]


def mapping(value: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], value) if isinstance(value, Mapping) else {}


def sequence(value: object) -> list[object]:
    return cast(list[object], value) if isinstance(value, list) else []


def records(value: object) -> list[Mapping[str, object]]:
    return [mapping(item) for item in sequence(value)]


def strings(value: object) -> list[str]:
    return [str(item) for item in sequence(value)]


def eligible(fact: Mapping[str, object]) -> bool:
    return fact.get("status") == "confirmed" and fact.get("public_use") in ("yes", "conditional")


def check_selection(inp: RenderInput) -> None:
    fields = mapping(inp.snapshot.get("fields"))
    for kind, key, selected in (
        ("segment", "s3.segments", inp.selection.segment_id),
        ("pillar", "s7.pillars", inp.selection.pillar_id),
        ("campaign", "s7.campaigns", inp.selection.campaign_id),
    ):
        if selected is not None and not any(
            item.get("id") == selected for item in records(fields.get(key))
        ):
            raise ValueError(f"Unknown {kind}_id in snapshot: {selected}")
    if inp.selection.fact_ids is not None:
        ids = {str(fact.get("fact_id")) for fact in records(inp.snapshot.get("fact_ledger"))}
        if set(inp.selection.fact_ids) - ids:
            raise ValueError("Unknown fact_ids in snapshot")


def fact_aliases(inp: RenderInput) -> dict[str, str]:
    """Reserve numeric suffixes before allocating fallback ids to avoid collisions."""
    facts = records(inp.snapshot.get("fact_ledger"))
    numbers = [re.search(r"(\d+)$", str(fact["fact_id"])) for fact in facts]
    reserved = {int(match[1]) for match in numbers if match is not None}
    used: set[int] = set()
    aliases: dict[str, str] = {}
    for index, (fact, match) in enumerate(zip(facts, numbers, strict=True), 1):
        number = int(match[1]) if match is not None else index
        if number in used or (match is None and number in reserved):
            number = index
            while number in used or number in reserved:
                number += 1
        used.add(number)
        aliases[str(fact["fact_id"])] = f"F-{number:03d}"
    return aliases


def source_text(source: object) -> str:
    if isinstance(source, str):
        return source
    item = mapping(source)
    return f"{item.get('source_id', '')}/{item.get('locator', '')}"


def dial_words(value: int, left: str, right: str) -> str:
    """Doc 12 §2.3: exactly 50 leans right (the tie-breaking convention)."""
    if not 0 <= value <= 100:
        raise ValueError("Tone dial must be between 0 and 100")
    if value <= 15:
        return f"strongly {left}"
    if value <= 35:
        return f"mostly {left}"
    if value <= 64:
        return f"balanced, leaning {left if value < 50 else right}"
    if value <= 84:
        return f"mostly {right}"
    return f"strongly {right}"


class Context:
    def __init__(self, inp: RenderInput) -> None:
        check_selection(inp)
        self.inp = inp
        self.fields = mapping(inp.snapshot.get("fields"))
        self.proposed = frozenset(strings(inp.snapshot.get("proposed_keys")))
        self.fact_ids = fact_aliases(inp)
        self.public_ids = {
            str(fact["fact_id"])
            for fact in records(inp.snapshot.get("fact_ledger"))
            if eligible(fact)
        }
        self.aliases: dict[str, str] = {}

    def get(self, path: str) -> object:
        # Snapshot fields have dotted literal keys; suffixes use JSON-style paths.
        roots = {**self.inp.snapshot, **self.fields}
        candidates = [
            key for key in roots if path == key or path.startswith((key + ".", key + "["))
        ]
        if not candidates:
            return None
        root = max(candidates, key=len)
        value = roots[root]
        for name, index in re.findall(r"\.([^.[\]]+)|\[(\d+)\]", path[len(root) :]):
            if index:
                items = sequence(value)
                value = items[int(index)] if int(index) < len(items) else None
            else:
                value = mapping(value).get(name)
        return value

    def is_proposed(self, path: str) -> bool:
        return any(path == key or path.startswith((key + ".", key + "[")) for key in self.proposed)

    def mark(self, text: str, path: str) -> str:
        # Keep proposal metadata separate until complete lines are assembled.
        return text + (_PROPOSED if self.is_proposed(path) else "")

    def show(self, path: str, *, value: object = None) -> str:
        data = self.get(path) if value is None else value
        if data is None or data == "" or data == [] or data == {}:
            return "none supplied"
        if isinstance(data, Mapping):
            raise ValueError(f"Structured field {path} requires an explicit renderer")
        if isinstance(data, list):
            return "; ".join(
                self.show(f"{path}[{index}]", value=item)
                for index, item in enumerate(sequence(data))
            )
        if isinstance(data, bool):
            return self.mark("yes" if data else "no", path)
        text = f"{data:,}" if isinstance(data, int | float) else str(data)
        return self.mark(text, path)

    def line(self, label: str, path: str) -> str:
        return f"{label}: {self.show(path)}"

    def lines(self, fields: Iterable[tuple[str, str]]) -> list[str]:
        return [self.line(label, path) for label, path in fields if self.get(path) is not None]

    def cite(self, ids: Iterable[str]) -> str:
        citations = []
        for real_id in ids:
            if real_id in self.public_ids:
                display = self.fact_ids[real_id]
                self.aliases[display] = real_id
                citations.append(f"[{display}]")
        return " ".join(citations)

    def finish(self, name: str, lines: Iterable[str], **attrs: str) -> Rendered:
        attributes = "".join(
            f' {key}="{escape(value, quote=True)}"' for key, value in sorted(attrs.items())
        )
        rendered_lines = []
        for line in lines:
            if line.startswith(("Tone:", "Extra tone:")):
                rendered_lines.append(line.replace(_PROPOSED, " (proposed)"))
            else:
                rendered_lines.append(
                    line.replace(_PROPOSED, "").rstrip()
                    + (" (proposed)" if _PROPOSED in line else "")
                )
        body = "\n".join(rendered_lines) or "none supplied"
        # Defence in depth: withheld ledger text can also be duplicated in fields,
        # passages, exemplars or the brief. Never leak it through another block.
        candidates = mapping(self.inp.snapshot.get("retrieval_candidates"))
        facts = records(self.inp.snapshot.get("fact_ledger")) + records(candidates.get("facts"))
        withheld = sorted(
            {str(fact["statement"]) for fact in facts if not eligible(fact)},
            key=lambda statement: (-len(statement), statement),
        )
        for statement in withheld:
            if statement:
                body = body.replace(statement, "[withheld fact]")
        return Rendered(
            name,
            VERSION,
            f"<{name}{attributes}>\n{body}\n</{name}>",
            MappingProxyType(dict(self.aliases)),
        )


def selected(ctx: Context, key: str, real_id: str | None) -> tuple[str, Mapping[str, object]]:
    for index, item in enumerate(records(ctx.get(key))):
        if item.get("id") == real_id:
            return f"{key}[{index}]", item
    return key, {}


def _untrusted(tag: str, text: str) -> str:
    """Local containment only; #54 owns the central injection policy."""
    safe = re.sub(r"</untrusted_", "&lt;/untrusted_", text, flags=re.IGNORECASE)
    return f"<untrusted_{tag}>\n{safe}\n</untrusted_{tag}>"
