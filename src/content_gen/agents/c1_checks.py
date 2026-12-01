"""Runtime guards for the strategist's schema-checked (still display-ID) plan."""

import re
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction
from typing import cast

from content_gen.prompts.blocks.core import mapping, records, strings

ID_FIELDS = {
    "pillar_id": "s7.pillars",
    "segment_id": "s3.segments",
    "objective_id": "s4.objectives",
}
_ALIASED_FIELDS = (("message_id", "M"), ("cta_id", "CTA"))
_RENDERED_ALIAS_ERRORS = {
    key: f"{key} must be a rendered {prefix} alias" for key, prefix in _ALIASED_FIELDS
}
_ANGLE_IDS_ERROR = "Use A1, A2 and A3 exactly once each"
_LEVER_ERROR = "emotional_lever must fully match [a-z][a-z0-9_]*"
_DIVERSITY_ERROR = "Each pair of angles must differ in hook_style or emotional_lever"
SAFE_PLAN_ERRORS = frozenset(
    (*_RENDERED_ALIAS_ERRORS.values(), _ANGLE_IDS_ERROR, _LEVER_ERROR, _DIVERSITY_ERROR)
)


def rotation_ranking(snapshot: Mapping[str, object]) -> list[str]:
    """Rank by target share minus observed share; ties use snapshot pillar order.

    With incomplete or all-zero weights use equal shares. Ignore posts for retired
    pillars. With no history the largest target share gets first preference.
    """
    pillars = records(mapping(snapshot.get("fields")).get("s7.pillars"))
    ids = [str(p["id"]) for p in pillars]
    weights = [p.get("weight") for p in pillars]
    numeric = [
        Fraction(str(w))
        for w in weights
        if isinstance(w, int | float) and not isinstance(w, bool) and w >= 0
    ]
    if len(numeric) != len(ids) or not sum(numeric):
        numeric = [Fraction(1)] * len(ids)
    counts = Counter(str(p.get("pillar_id")) for p in records(snapshot.get("recent_posts")))
    total = max(1, sum(counts[i] for i in ids))
    weight_sum = sum(numeric)
    deficit = {i: w * total - counts[i] * weight_sum for i, w in zip(ids, numeric, strict=True)}
    return sorted(ids, key=deficit.__getitem__, reverse=True)


def plan_errors(
    plan: dict[str, object],
    intent: Mapping[str, object],
    fields: Mapping[str, object],
    aliases: Mapping[str, str],
) -> list[str]:
    errors: list[str] = []
    for key, source in ID_FIELDS.items():
        if not any(row.get("id") == plan[key] for row in records(fields.get(source))):
            errors.append(f"Unknown {key}: {plan[key]}")
    for key in ("pillar_id", "segment_id", "campaign_id"):
        if intent.get(key) is not None and plan.get(key) != intent[key]:
            errors.append(f"{key} must match the intent: {intent[key]}")
    for key, prefix in _ALIASED_FIELDS:
        alias = plan[key]
        if key == "cta_id" and alias is None:
            continue
        if not isinstance(alias, str) or not alias.startswith(prefix) or alias not in aliases:
            errors.append(_RENDERED_ALIAS_ERRORS[key])

    angles = records(plan["angles"])
    if {angle["id"] for angle in angles} != {"A1", "A2", "A3"}:
        errors.append(_ANGLE_IDS_ERROR)
    if any(not re.fullmatch(r"[a-z][a-z0-9_]*", str(a["emotional_lever"])) for a in angles):
        errors.append(_LEVER_ERROR)
    elif len({(a["hook_style"], a["emotional_lever"]) for a in angles}) != len(angles):
        errors.append(_DIVERSITY_ERROR)
    styles = records(fields.get("s5.hooks.styles"))
    allowed = {s["style"] for s in styles if s.get("allowed") in (True, "yes")}
    for angle in angles:
        if styles and angle["hook_style"] not in allowed:
            errors.append(f"Disallowed hook_style: {angle['hook_style']}")
        for alias in strings(angle["allowed_fact_ids"]):
            if not alias.startswith("F-") or alias not in aliases:
                errors.append(f"Unknown fact alias: {alias}")
    return errors


def map_plan(
    plan: dict[str, object], aliases: Mapping[str, str]
) -> tuple[dict[str, object], dict[str, str]]:
    used: dict[str, str] = {}

    def resolve(alias: str) -> str:
        used[alias] = aliases[alias]
        return used[alias]

    brief = dict(plan)
    brief.pop("campaign_id", None)  # Model-only echo; the contract keeps this ID on intent.
    brief["message_id"] = resolve(cast(str, plan["message_id"]))
    if isinstance(cta := plan["cta_id"], str):
        brief["cta_id"] = resolve(cta)
    brief["angles"] = [
        {**a, "allowed_fact_ids": [resolve(alias) for alias in strings(a["allowed_fact_ids"])]}
        for a in records(plan["angles"])
    ]
    return brief, used
