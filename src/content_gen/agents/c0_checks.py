"""Doc 12 C0: snapshot-scoped options, intent contract and preliminary claim checks."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache

from jsonschema import Draft202012Validator

from content_gen.contracts.boundary import contract_registry
from content_gen.prompts.blocks.core import mapping, records, strings
from content_gen.prompts.semantic import not_english, unknown_ids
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
SELECTION_SCOPE_ERROR = (
    "The campaign, pillar, audience, and platform must be compatible. "
    "Use null for the campaign unless the request names it."
)


@dataclass(frozen=True)
class Options:
    platforms: tuple[str, ...]
    labels: dict[str, dict[str, str]]
    default_segment: str | None
    campaigns: dict[str, Mapping[str, object]]
    pillars: dict[str, Mapping[str, object]]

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
            {str(row["id"]): row for row in records(fields.get("s7.campaigns"))},
            {str(row["id"]): row for row in records(fields.get("s7.pillars"))},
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

    def _scope(self, intent: Mapping[str, object]) -> dict[str, tuple[str, ...]]:
        allowed = {key: tuple(labels) for key, labels in self.labels.items()}
        allowed["platform"] = self.platforms
        campaign = self.campaigns.get(str(intent.get("campaign_id")), {})
        pillar = self.pillars.get(str(intent.get("pillar_id")), {})
        for field, restriction in (
            ("pillar_id", campaign.get("pillars", []) if campaign else None),
            ("platform", campaign.get("channels")),
            ("segment_id", campaign.get("audience")),
            ("segment_id", pillar.get("audiences")),
        ):
            if restriction is not None:
                scope = set(strings(restriction))
                allowed[field] = tuple(value for value in allowed[field] if value in scope)
        return allowed

    def apply_defaults(self, intent: dict[str, object]) -> bool:
        """Preserve selections; return False if a required default cannot be filled."""
        allowed = self._scope(intent)
        for field, default in (
            ("platform", self.default_platform),
            ("segment_id", self.default_segment),
        ):
            if intent.get(field) is None:
                choices = allowed[field]
                intent[field] = default if default in choices else next(iter(choices), None)
        return intent["platform"] is not None and intent["segment_id"] is not None

    def normalize(self, intent: dict[str, object], request: str) -> tuple[str, ...]:
        changes = []
        campaign = intent.get("campaign_id")
        if isinstance(campaign, str) and not self._selection_mentioned(
            "campaign_id", campaign, request
        ):
            intent["campaign_id"] = None
            changes.append("unrequested_campaign")

        if change := self._normalize_pillar_segment(intent, request):
            changes.append(change)

        ambiguities = []
        for row in records(intent.get("ambiguities")):
            field = str(row.get("field")).casefold()
            if field in ("segment", "audience"):
                field = "segment_id"
            value = intent.get(field)
            if (
                row.get("importance") == "high"
                and field in ("platform", "segment_id")
                and isinstance(value, str)
                and self._selection_mentioned(field, value, request)
            ):
                changes.append(f"explicit_{field}_ambiguity")
            else:
                ambiguities.append(row)
        intent["ambiguities"] = ambiguities
        return tuple(changes)

    def _normalize_pillar_segment(self, intent: dict[str, object], request: str) -> str | None:
        pillar_id = intent.get("pillar_id")
        segment_id = intent.get("segment_id")
        if not isinstance(pillar_id, str) or not isinstance(segment_id, str):
            return None
        audiences = self.pillars.get(pillar_id, {}).get("audiences")
        if (
            audiences is None
            or segment_id not in self.labels["segment_id"]
            or segment_id in strings(audiences)
        ):
            return None

        segment_named = self._selection_mentioned("segment_id", segment_id, request)
        if self._selection_mentioned("pillar_id", pillar_id, request):
            if segment_named:
                return None
            intent["segment_id"] = None
            return "segment_rescoped"

        if segment_named:
            compatible_pillars = [
                candidate
                for candidate in self._scope(intent)["pillar_id"]
                if segment_id in strings(self.pillars[candidate].get("audiences"))
            ]
            if len(compatible_pillars) == 1:
                intent["pillar_id"] = compatible_pillars[0]
                return "pillar_rescoped"
        intent["pillar_id"] = None
        return "unrequested_pillar"

    def _selection_mentioned(self, field: str, value: str, request: str) -> bool:
        label = self.labels.get(field, {}).get(value, "")
        return any(_mentions(request, name) for name in (value, label) if name)

    def errors(self, intent: Mapping[str, object]) -> list[str]:
        errors: list[str] = []
        for field, allowed in self._scope(intent).items():
            value = intent.get(field)
            if value is None or str(value) in allowed:
                continue
            errors.extend(unknown_ids([str(value)], allowed, label=field))
            unscoped = self.platforms if field == "platform" else self.labels[field]
            if str(value) in unscoped and SELECTION_SCOPE_ERROR not in errors:
                errors.append(SELECTION_SCOPE_ERROR)
        return errors


def _mentions(text: str, name: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.IGNORECASE))


def unsupported_request_language(request: str, snapshot: Mapping[str, object]) -> bool:
    fields = mapping(snapshot.get("fields"))
    names = {v for k, v in fields.items() if k.startswith("p.name.") and isinstance(v, str)}
    for key, props in (
        ("p.name.variants", ("spelling",)),
        ("p.name.glossary", ("name", "write_as")),
        ("p.offer.items", ("name",)),
    ):
        for row in records(fields.get(key)):
            names.update(v for prop in props if isinstance(v := row.get(prop), str))
    names.discard("")
    if names:
        alternatives = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        request = re.sub(
            r"(?<!\w)(?:" + alternatives + r")(?!\w)", " ", request, flags=re.IGNORECASE
        )
    # not_english itself requires at least four prose words, excluding social tokens.
    return bool(not_english({"request": request}))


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


_CURRENCY = r"(?:[$€£¥₹]|\b(?:USD|EUR|GBP|EGP|CAD|AUD|JPY|INR|AED|SAR)\b)"
_CARDINAL = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
    r"sixty|seventy|eighty|ninety|hundred|thousand|million|billion)\b"
)
_VALUE = (
    r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:hundred|thousand|million|billion|[kmb])\b)?"
    rf"|{_CARDINAL}(?:[ -]+(?:and[ -]+)?{_CARDINAL})*"
)
_AMOUNT = re.compile(
    rf"(?<!\w)(?:(?P<currency>{_CURRENCY})\s*)?(?P<number>{_VALUE})"
    rf"(?(currency)|(?:\s*(?P<unit>%|per\s+cent\b|percent\b|{_CURRENCY}|[^\W\d_]+))?)",
    re.IGNORECASE,
)


def _amounts(text: str) -> set[tuple[str, str]]:
    amounts = set()
    for match in _AMOUNT.finditer(text.casefold()):
        unit = match["currency"] or match["unit"] or ""
        if unit in {"percent", "per cent"}:
            unit = "%"
        number = " ".join(match["number"].replace(",", "").split())
        amounts.add((number, unit))
    return amounts


def missing_claims(intent: Mapping[str, object], snapshot: Mapping[str, object]) -> list[str]:
    """Screen requests for missing evidence; C6, not word overlap, is the real claim gate."""
    facts = [
        (_words(str(row["statement"])), _amounts(str(row["statement"])))
        for row in records(snapshot.get("fact_ledger"))
        if row.get("status") == "confirmed" and row.get("public_use") == "yes"
    ]
    missing = []
    for claim in records(intent["requested_claims"]):
        if claim["type"] not in ("number", "offer", "comparison", "guarantee"):
            continue
        text = str(claim["text"])
        words = _words(text)
        amounts = _amounts(text)
        if not words or not any(
            len(words & fact) >= 0.6 * len(words) and amounts <= fact_amounts
            for fact, fact_amounts in facts
        ):
            # The vendored needs_input_item is a nonempty string, not an object.
            missing.append(f"fact_ledger: provide support for requested claim: {text[:80]}")
    return missing
