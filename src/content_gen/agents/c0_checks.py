"""Doc 12 C0: snapshot-scoped options, intent contract and preliminary claim checks."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache

from jsonschema import Draft202012Validator

from content_gen.contracts.boundary import contract_registry
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.semantic import unknown_ids
from content_gen.prompts.untrusted import neutralize

_RESULT_URI = (
    "https://elcode.dev/contracts/content/0.1.0/operations/generate_captions.result.schema.json"
)


@cache
def intent_schema() -> dict[str, object]:
    """Inline the intent's shared scalar refs: guided decoding also runs offline."""
    resolver = contract_registry().resolver(_RESULT_URI)

    def inline(node: object) -> object:
        if isinstance(node, list):
            return [inline(item) for item in node]
        if isinstance(node, dict):
            if set(node) == {"$ref"}:
                return resolver.lookup(node["$ref"]).contents
            return {key: inline(value) for key, value in node.items()}
        return node

    intent = mapping(resolver.lookup("#/$defs/intent").contents)
    return {key: inline(value) for key, value in intent.items()}


@cache
def intent_validator() -> Draft202012Validator:
    return Draft202012Validator(intent_schema(), registry=contract_registry())


# intent field, option list label, snapshot key, display field
_LISTS = (
    ("pillar_id", "pillars", "s7.pillars", "name"),
    ("campaign_id", "campaigns", "s7.campaigns", "name"),
    ("segment_id", "segments", "s3.segments", "name"),
    ("objective_id", "objectives", "s4.objectives", "statement"),
    ("cta_id", "ctas", "s4.ctas", "wording"),
)


@dataclass(frozen=True)
class Options:
    platforms: tuple[str, ...]
    labels: dict[str, dict[str, str]]
    default_segment: str | None

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, object]) -> "Options":
        fields = mapping(snapshot.get("fields"))
        return cls(
            tuple(str(row["platform"]) for row in records(fields.get("p.channels"))),
            {
                field: {str(row["id"]): str(row[label]) for row in records(fields.get(key))}
                for field, _, key, label in _LISTS
            },
            next(
                (
                    str(row["id"])
                    for row in records(fields.get("s3.segments"))
                    if row.get("priority") == 1
                ),
                None,
            ),
        )

    @property
    def default_platform(self) -> str | None:
        return self.platforms[0] if self.platforms else None

    def render(self) -> str:
        platforms = "; ".join(neutralize(p) for p in self.platforms)
        lines = [f"platforms: {platforms} | language: English (release 1)"]
        for field, label, _, _ in _LISTS:
            entries = (
                f"{neutralize(key)} {' '.join(neutralize(name).split())}"
                for key, name in self.labels[field].items()
            )
            lines.append(f"{label}: {'; '.join(entries)}")
        return "\n".join(lines)

    def errors(self, intent: Mapping[str, object]) -> list[str]:
        errors: list[str] = []
        for field, allowed in {"platform": self.platforms, **self.labels}.items():
            value = intent.get(field)
            if value is not None:
                errors.extend(unknown_ids([str(value)], allowed, label=field))
        return errors


_STOP = frozenset(
    [
        "the",
        "and",
        "for",
        "from",
        "into",
        "that",
        "this",
        "with",
        "without",
        "are",
        "was",
        "were",
        "will",
        "have",
        "has",
        "their",
        "our",
        "your",
        "they",
        "them",
        "its",
        "than",
        "can",
        "about",
        "which",
        "who",
        "you",
        "not",
        "but",
    ]
)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W\d_]{3,}", text.casefold())) - _STOP


def missing_claims(intent: Mapping[str, object], snapshot: Mapping[str, object]) -> list[str]:
    """Screen requests for missing evidence; C6, not word overlap, is the real claim gate."""
    facts = [
        _words(str(row["statement"]))
        for row in records(snapshot.get("fact_ledger"))
        if row.get("status") == "confirmed" and row.get("public_use") == "yes"
    ]
    missing = []
    for claim in records(intent["requested_claims"]):
        if claim["type"] not in ("number", "offer", "comparison", "guarantee"):
            continue
        text = str(claim["text"])
        words = _words(text)
        if not words or not any(len(words & fact) >= 0.6 * len(words) for fact in facts):
            # The vendored needs_input_item is a nonempty string, not an object.
            missing.append(f"fact_ledger: provide support for requested claim: {text[:80]}")
    return missing
