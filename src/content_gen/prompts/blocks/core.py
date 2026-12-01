"""Shared deterministic formatting and runtime guards for block renderer v1."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from types import MappingProxyType
from typing import Literal, Protocol, TypedDict, Unpack, cast

from content_gen.prompts.untrusted import UntrustedKind, neutralize, wrap_untrusted

VERSION = "1.0.0"
_DISPLAY_ID = re.compile(r"\b(?:F-\d+|M\d+|CTA\d+|L-\d+)\b")
_FACT_CITATION = re.compile(r"\[(F-\d+)\]")


class FactScopeError(ValueError):
    """A citation or required ledger row cannot be supplied safely."""


@dataclass(frozen=True, slots=True)
class CandidateRow:
    display_id: str
    real_id: str
    kind: Literal["fact", "passage", "asset"]
    selectable: bool


@dataclass(frozen=True)
class Line:
    text: str
    proposed: bool = False
    final: bool = False  # XML-escaped untrusted payload; never rewrite it.
    option_alias: str | None = None  # Identifies this option row, never a mention in its text.
    candidates: tuple[CandidateRow, ...] = ()

    def render(self) -> str:
        return self.text + (" (proposed)" if self.proposed else "")


BlockLine = str | Line


@dataclass(frozen=True)
class Selection:
    segment_id: str | None = None
    pillar_id: str | None = None
    campaign_id: str | None = None
    platform: str = "instagram"
    brief: str = ""
    fact_ids: tuple[str, ...] | None = None
    passage_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class RenderInput:
    """A validated snapshot; no retrieval, mutation or model calls occur here."""

    snapshot: Mapping[str, object]
    selection: Selection
    # Use snapshot IDs where the agent's task or output spec refers to them.
    canonical_strategy_ids: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        check_selection(self)


@dataclass(frozen=True)
class Rendered:
    name: str
    version: str
    text: str
    aliases: Mapping[str, str]
    removable: int = 0
    fact_dependencies: frozenset[str] = frozenset()
    removable_fact_ids: tuple[str, ...] = ()
    selectable_aliases: frozenset[str] = frozenset()
    candidates: tuple[CandidateRow, ...] = ()


class RenderOptions(TypedDict, total=False):
    variant: str | None
    max_recent: int
    max_exemplars: int
    max_learned: int
    max_facts: int
    max_voc: int
    max_hooks: int
    include_hook_policy: bool
    selected_facts_only: bool
    pinned_fact_ids: frozenset[str]


class Renderer(Protocol):
    def __call__(self, inp: RenderInput, **options: Unpack[RenderOptions]) -> Rendered: ...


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
    if inp.selection.passage_ids is not None:
        candidates = mapping(inp.snapshot.get("retrieval_candidates"))
        ids = {str(item["passage_id"]) for item in records(candidates.get("passages"))}
        if set(inp.selection.passage_ids) - ids:
            raise ValueError("Unknown passage_ids in snapshot")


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


def always_on(fact: Mapping[str, object]) -> bool:
    return fact.get("always_on") is True or any(
        key.startswith("p.constraints.legal") for key in strings(fact.get("linked_fields"))
    )


def fact_row(display: str, fact: Mapping[str, object]) -> str:
    row = f"{display} [{fact['type']}] {fact['statement']} ({source_text(fact['source'])})"
    if fact.get("public_use") == "conditional":
        condition = fact.get("condition")
        if not isinstance(condition, str) or not condition.strip():
            raise FactScopeError(f"Conditional fact {display} requires a public-use condition")
        row += f"; public use only when: {condition}"
    if fact.get("type") == "claim_of_belief":
        row += "; messaging/belief only, not a measurable fact"
    return row


class Context:
    def __init__(self, inp: RenderInput, options: RenderOptions | None = None) -> None:
        check_selection(inp)
        self.inp = inp
        self.fields = mapping(inp.snapshot.get("fields"))
        self.proposed = frozenset(strings(inp.snapshot.get("proposed_keys")))
        self.fact_ids = fact_aliases(inp)
        self.fact_ids_by_display = {display: real_id for real_id, display in self.fact_ids.items()}
        ledger = records(inp.snapshot.get("fact_ledger"))
        candidates = mapping(inp.snapshot.get("retrieval_candidates"))
        all_facts = ledger + records(candidates.get("facts"))
        denied = {str(fact["fact_id"]) for fact in all_facts if not eligible(fact)}
        self.withheld = [fact for fact in all_facts if str(fact["fact_id"]) in denied]
        self._private_phrases = set().union(
            *(_content_pairs(str(fact["statement"])) for fact in self.withheld)
        )
        self.ledger_rows, self.removable_fact_ids = self._select_facts(
            ledger, denied, options or {}
        )
        self.public_ids = frozenset(self.ledger_rows)
        self.fact_dependencies: set[str] = set()
        self.allocations = dict(self.fact_ids)
        for key, prefix, id_key in (
            ("s4.key_messages", "M", "id"),
            ("s4.ctas", "CTA", "id"),
            ("learned_rules", "L-", "rule_id"),
        ):
            for index, item in enumerate(records(self.get(key)), 1):
                real_id = str(item.get(id_key, item.get("id", index)))
                self.allocations[real_id] = f"{prefix}{index}"
        self.aliases: dict[str, str] = {}

    def _select_facts(
        self, ledger: list[Mapping[str, object]], denied: set[str], options: RenderOptions
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        pinned = options.get("pinned_fact_ids", frozenset()) | {
            str(fact["fact_id"]) for fact in ledger if always_on(fact)
        }
        chosen = self.inp.selection.fact_ids
        limit = options.get("max_facts")
        selected_only = options.get("selected_facts_only", False)
        rows: dict[str, str] = {}
        for fact in ledger:
            real_id = str(fact["fact_id"])
            if real_id in denied or (
                chosen is not None and real_id not in chosen and real_id not in pinned
            ):
                continue
            row = fact_row(self.fact_ids[real_id], fact)
            if not self.blocked_text(row):
                rows[real_id] = row
        if not pinned <= rows.keys():
            raise FactScopeError("A mandatory fact cannot be emitted safely")

        if limit is None and not selected_only:
            return rows, tuple(real_id for real_id in rows if real_id not in pinned)
        ranking = chosen if chosen is not None else (() if selected_only else tuple(rows))
        ranked = tuple(
            real_id
            for real_id in dict.fromkeys(ranking)
            if real_id in rows and real_id not in pinned
        )
        removable = ranked[:limit]
        included = (*removable, *(real_id for real_id in rows if real_id in pinned))
        return {real_id: rows[real_id] for real_id in included}, removable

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

    def annotate(self, text: str, *paths: str) -> Line:
        return Line(
            text,
            any(
                self.is_proposed(path)
                or any(key.startswith((path + ".", path + "[")) for key in self.proposed)
                for path in paths
            ),
        )

    def mark(self, text: str, path: str) -> str:
        # Only the tone line deliberately retains one marker per dial.
        return self.annotate(text, path).render()

    def supports(self, ids: Iterable[str]) -> bool:
        requested = set(ids)
        if not requested <= self.public_ids:
            return False
        self.fact_dependencies.update(requested)
        return True

    def supports_citations(self, text: str) -> bool:
        """Track emitted, literal citations, rejecting unknown and out-of-scope IDs."""
        cited = set(_FACT_CITATION.findall(text))
        return cited <= self.fact_ids_by_display.keys() and self.supports(
            self.fact_ids_by_display[display] for display in cited
        )

    def allowed(self, path: str) -> bool:
        match = re.match(r"(.+?\[\d+\])", path)
        if match:
            item = mapping(self.get(match[1]))
            ids = strings(item.get("fact_ids")) + strings(item.get("linked_proof"))
            if item.get("fact_id"):
                ids.append(str(item["fact_id"]))
            if ids and not self.supports(ids):
                return False
        if path in (
            "s4.value_prop",
            "s4.positioning.statement",
            "s4.positioning.category",
            "s4.differentiators",
            "s4.promise",
        ):
            return self.supports(str(item["fact_id"]) for item in records(self.get("s4.rtb")))
        linked = [
            str(fact["fact_id"])
            for fact in self.withheld
            if any(
                path == key or path.startswith((key + ".", key + "["))
                for key in strings(fact.get("linked_fields"))
                if "[" in key or "[" not in path
            )
        ]
        return not linked

    def blocked_text(self, text: str) -> bool:
        # Legacy projections can duplicate a claim without carrying its links.
        # Fail closed on verbatim claims and shared distinctive word pairs,
        # including singular/plural variants (e.g. multidisciplinary team[s]).
        return any(
            str(fact["statement"]).casefold() in text.casefold() for fact in self.withheld
        ) or bool(_content_pairs(text) & self._private_phrases)

    def passage_allowed(self, passage: Mapping[str, object]) -> bool:
        if passage.get("instruction_like") is True or self.blocked_text(
            str(passage.get("text", ""))
        ):
            return False
        evidence_ids = set(strings(passage.get("evidence_ids")))
        source = mapping(passage.get("source"))
        for fact in self.withheld:
            links = {str(fact["fact_id"]), *strings(fact.get("evidence_ids"))}
            if evidence_ids & links:
                return False
            fact_source = mapping(fact.get("source"))
            if fact_source and source.get("source_id") == fact_source.get("source_id"):
                return False
        return self.supports(strings(passage.get("fact_ids")))

    def reference(self, real_id: str) -> str:
        display = self.allocations[real_id]
        self.aliases[display] = real_id
        return display

    def untrusted(
        self,
        kind: UntrustedKind,
        text: str,
        *paths: str,
        attrs: Mapping[str, str] | None = None,
    ) -> Line:
        if self.blocked_text(text):
            return Line("", final=True)
        # Finish proposal annotation BEFORE the central wrapper removes controls
        # and XML-escapes the final payload. No string rewriting follows it.
        payload = self.annotate(text, *paths).render()
        return Line(wrap_untrusted(kind, payload, attrs=attrs), final=True)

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
            return "yes" if data else "no"
        return f"{data:,}" if isinstance(data, int | float) else str(data)

    def line(self, label: str, path: str) -> Line:
        if not self.allowed(path):
            return Line("")
        return self.annotate(f"{label}: {self.show(path)}", path)

    def lines(self, fields: Iterable[tuple[str, str]]) -> list[BlockLine]:
        return [self.line(label, path) for label, path in fields if self.get(path) is not None]

    def cite(self, ids: Iterable[str]) -> str:
        real_ids = tuple(ids)
        if not self.supports(real_ids):
            return ""
        return " ".join(f"[{self.reference(real_id)}]" for real_id in real_ids)

    def finish(
        self,
        name: str,
        lines: Iterable[BlockLine],
        *,
        removable: int = 0,
        removable_fact_ids: tuple[str, ...] = (),
        ledger_exclusions: frozenset[str] = frozenset(),
        **attrs: str,
    ) -> Rendered:
        attributes = "".join(
            f' {key}="{neutralize(value).replace(chr(34), "&quot;")}"'
            for key, value in sorted(attrs.items())
        )
        rendered_lines = []
        alias_sources = []
        selectable = set[str]()
        candidates: list[CandidateRow] = []
        for item in lines:
            line = item if isinstance(item, Line) else Line(item)
            if line.text and (line.final or not self.blocked_text(line.text)):
                candidates.extend(line.candidates)
                if line.final:  # wrap_untrusted already escaped it; its data cannot cite facts.
                    rendered_lines.append(line.text)
                else:
                    safe = neutralize(line.render())
                    rendered_lines.append(safe)
                    alias_sources.append(safe)
                    if line.option_alias is not None:
                        selectable.add(line.option_alias)
        body = "\n".join(rendered_lines) or "none supplied"
        trusted = "\n".join(alias_sources)
        if not self.supports_citations(trusted):
            raise FactScopeError("Fact citation is not in the rendered ledger")
        # Include aliases mentioned in source locators and exclusion notes too.
        known = self.aliases | {display: real_id for real_id, display in self.allocations.items()}
        for display in _DISPLAY_ID.findall(trusted):
            if display not in known:
                raise ValueError(f"Unresolvable display id: {display}")
            real_id = known[display]
            if (
                name == "fact_ledger"
                and display in self.fact_ids_by_display
                and real_id not in self.public_ids
                and display not in ledger_exclusions
            ):
                continue
            self.aliases[display] = real_id
        return Rendered(
            name,
            VERSION,
            f"<{name}{attributes}>\n{body}\n</{name}>",
            MappingProxyType(dict(self.aliases)),
            removable,
            frozenset(self.fact_dependencies),
            removable_fact_ids,
            frozenset(selectable),
            tuple(candidates),
        )


def selected(ctx: Context, key: str, real_id: str | None) -> tuple[str, Mapping[str, object]]:
    for index, item in enumerate(records(ctx.get(key))):
        if item.get("id") == real_id:
            return f"{key}[{index}]", item
    return key, {}


def _content_pairs(text: str) -> set[tuple[str, str]]:
    words = [
        word.removesuffix("s") if len(word) > 4 else word
        for word in re.findall(r"[a-z]+", text.casefold())
    ]
    common = {"that", "this", "their", "with", "from", "around", "have", "will", "your"}
    return {
        (left, right)
        for left, right in pairwise(words)
        if len(left) >= 4 and len(right) >= 4 and left not in common and right not in common
    }
