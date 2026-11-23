"""Revalidate the final C6 receipts against the emitted text and the stored request."""

import json
import re
from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import cast

from content_gen.agents.c2_checks import selection_errors, unique_candidates
from content_gen.agents.c4_checks import BriefPrice, brief_prices, hook_cta_valid, price_tokens
from content_gen.agents.c6_checks import (
    AuditText,
    _locate,
    audit_detections,
    audit_errors,
    field_citations,
    final_audit,
)
from content_gen.agents.c8_checks import field_errors, rewrite_audit_text
from content_gen.agents.caption_types import ClaimUse
from content_gen.prompts.blocks.core import (
    Context,
    FactScopeError,
    RenderInput,
    Selection,
    mapping,
    records,
    strings,
)
from content_gen.prompts.blocks.retrieved import assets, evidence, fact_ledger

CAPTION_AUDIT_RECEIPTS = "_caption_audit_receipts"


def _caption_audit_receipt(candidate: Mapping[str, object], audit: Mapping[str, object]) -> str:
    payload = (candidate["caption"], candidate["claims_used"], audit["claims"])
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def caption_audit_receipts(output: Mapping[str, object]) -> dict[str, str]:
    audits = {row["candidate"]: row for row in records(output.get("audits"))}
    return {
        str(row["angle_id"]): _caption_audit_receipt(row, audits[row["angle_id"]])
        for row in records(output.get("candidates"))
    }


class AuditedCaption(dict[str, object]):
    """Carry the receipt alongside a caption's contract fields until it is stored."""

    def __init__(self, candidate: dict[str, object], audit: Mapping[str, object]) -> None:
        super().__init__(candidate)
        self.audit_receipt = _caption_audit_receipt(candidate, audit)


def carried_audit_receipts(output: Mapping[str, object]) -> dict[str, str]:
    return {
        str(row["angle_id"]): row.audit_receipt
        for row in records(output.get("candidates"))
        if isinstance(row, AuditedCaption)
    }


def _passing_errors(
    text: AuditText,
    audit: Mapping[str, object],
    facts: Mapping[str, str],
    prices: Sequence[BriefPrice],
) -> list[str]:
    angle = text.angle_id
    detected = audit_detections(text)
    public = {key: key for key in facts}
    errors = audit_errors({"audits": [audit]}, {angle: text}, {angle: detected}, public, prices)
    if not errors and final_audit(audit, text, detected, public, facts)["pass"] is not True:
        errors.append(f"{angle}: submitted facts do not support the final claims.")
    return errors


def _caption_uses_match(
    text: str, uses: list[Mapping[str, object]], claims: list[Mapping[str, object]]
) -> bool:
    actual = [
        (claim["fact_id"], bounds)
        for claim, bounds in zip(claims, _locate(text, claims), strict=True)
        if claim["verdict"] == "supported" and claim.get("fact_id") is not None
    ]
    matched: set[int] = set()
    used: set[tuple[object, tuple[int, int]]] = set()
    for use in uses:
        span, fact_id = str(use["text_span"]), use["fact_id"]
        if not span.strip() or price_tokens(span):
            return False
        # C3 declarations can overlap; only the C6 atomic rows consume nonoverlapping spans.
        for occurrence in re.finditer(re.escape(span), text):
            start, end = occurrence.span()
            key = (fact_id, (start, end))
            if key in used:
                continue
            matches = {
                i
                for i, (fact, bounds) in enumerate(actual)
                if fact == fact_id
                and bounds is not None
                and (
                    start <= bounds[0] <= bounds[1] <= end or bounds[0] <= start <= end <= bounds[1]
                )
            }
            if matches:
                matched.update(matches)
                used.add(key)
                break
        else:
            return False
    return len(matched) == len(actual)


def _evidence_errors(selection: Mapping[str, object], snapshot: Mapping[str, object]) -> list[str]:
    try:
        candidates = unique_candidates(snapshot)
        inp = RenderInput(
            {**snapshot, "retrieval_candidates": candidates},
            Selection(fact_ids=tuple(str(row["fact_id"]) for row in candidates["facts"])),
        )
        index = {
            row.real_id: row
            for render in (fact_ledger, evidence, assets)
            for row in render(inp).candidates
        }
    except (FactScopeError, ValueError):
        return ["Evidence candidates are invalid in the submitted snapshot."]
    return selection_errors(dict(selection), index)


def _caption_errors(
    data: Mapping[str, object],
    output: Mapping[str, object],
    facts: Mapping[str, str],
    scope: Context,
) -> list[str]:
    candidates = records(output["candidates"])
    audits = {str(row["candidate"]): row for row in records(output["audits"])}
    angles = [str(row["angle_id"]) for row in candidates]
    brief = mapping(output["brief"])
    planned_angles = records(brief["angles"])
    plan = {angle["id"]: strings(angle["allowed_fact_ids"]) for angle in planned_angles}
    if any(fact_id not in facts for ids in plan.values() for fact_id in ids):
        return ["Brief angle facts must belong to the submitted public ledger."]
    if errors := _evidence_errors(mapping(output["evidence_selection"]), scope.inp.snapshot):
        return errors
    rank = strings(output["rank"])
    if (
        len(plan) != len(planned_angles)
        or not set(angles) <= plan.keys()
        or sorted(angles) != sorted(rank)
        or sorted(rank) != sorted(str(row["candidate"]) for row in records(output["audits"]))
        or sorted(rank) != sorted(str(row["candidate"]) for row in records(output["scores"]))
        or output["recommended"] != rank[0]
    ):
        return ["Rank, scores and final audits must refer to the displayed caption angles."]
    for prior in records(output.get("prior_audits")):
        if any(
            claim.get("fact_id") is not None and claim["fact_id"] not in facts
            for claim in records(prior["claims"])
        ):
            return ["Prior audit citations must belong to the submitted public ledger."]
    submitted_brief = mapping(data.get("brief"))
    if submitted_brief and mapping(output["intent"])["platform"] != submitted_brief["platform"]:
        return ["The caption platform must match the submitted brief."]
    prices = brief_prices(submitted_brief)
    cta_required = brief["cta_id"] is not None
    cta_ids = {row["id"] for row in records(scope.fields.get("s4.ctas"))}
    for row in candidates:
        text = AuditText(str(row["angle_id"]), str(row["caption"]))
        cta = cast(str | None, row["cta"])
        if (
            (cta is not None) != cta_required
            or (row["cta_id"] is not None) != cta_required
            or (cta_required and row["cta_id"] not in cta_ids)
            or not hook_cta_valid(text.caption, str(row["hook"]), cta, cta_required=cta_required)
        ):
            return ["The hook and CTA must match the audited caption and submitted CTA choices."]
        if scope.blocked_text(text.caption):
            return ["A caption contains withheld text."]
        audit = audits[text.angle_id]
        if errors := _passing_errors(text, audit, facts, prices):
            return errors
        uses = records(row["claims_used"])
        if any(use["fact_id"] not in plan[text.angle_id] for use in uses):
            return [f"{text.angle_id}: cited facts must belong to the matching brief angle."]
        if not _caption_uses_match(text.caption, uses, records(audit["claims"])):
            return [f"{text.angle_id}: declared citations must match the supported factual claims."]
    return []


def _rewrite_errors(
    data: Mapping[str, object],
    output: Mapping[str, object],
    facts: Mapping[str, str],
    scope: Context,
) -> list[str]:
    original, current = str(data["caption"]), str(data["current_text"])
    errors = field_errors(output, current, cast(int, data["max_chars"]), facts)
    audits = records(output["audits"])
    if [row["option_index"] for row in records(output["lint"])] != [1, 2, 3] or [
        row["candidate"] for row in audits
    ] != ["1", "2", "3"]:
        errors.append("Rewrite options must have matching ordered lint and audit results.")
    if errors:
        return errors
    caption_field = data["target_kind"] == "caption"
    start = original.index(current) if caption_field else 0
    for option, audit in zip(records(output["options"]), audits, strict=True):
        replacement = str(option["text"])
        post = original.replace(current, replacement, 1) if caption_field else replacement
        if scope.blocked_text(post):
            return ["A rewritten post contains withheld text."]
        projection = rewrite_audit_text(original, current, replacement) if caption_field else post
        text = AuditText(str(audit["candidate"]), projection)
        if errors := _passing_errors(text, audit, facts, ()):
            return errors
        expected = field_citations(
            post, projection, records(audit["claims"]), start, len(replacement)
        )
        if expected != [ClaimUse.from_dict(row) for row in records(option["claims_used"])]:
            return ["Rewrite citations must match the audited occurrences inside the option."]
    return []


def caption_result_errors(
    operation: str, data: Mapping[str, object], output: Mapping[str, object]
) -> list[str]:
    if "candidates" not in output and "options" not in output:
        return []
    snapshot = mapping(data["snapshot"])
    try:
        scope = Context(RenderInput(snapshot, Selection()))
    except FactScopeError:
        return ["Required facts are unavailable in the submitted snapshot."]
    facts = {
        str(row["fact_id"]): str(row["statement"])
        for row in records(snapshot["fact_ledger"])
        if row["fact_id"] in scope.public_ids
    }
    if operation == "content.rewrite_caption_field":
        return _rewrite_errors(data, output, facts, scope)
    return _caption_errors(data, output, facts, scope)
