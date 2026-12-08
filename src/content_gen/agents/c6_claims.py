"""C6 verifies captions against the rendered ledger; C3 retry policy belongs to the graph."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from jsonschema import Draft202012Validator

from content_gen.agents.c4_checks import BriefPrice, sentence_ranges
from content_gen.agents.c6_checks import (
    CaptionAudit,
    DetectedSpan,
    align_claim_spans,
    approved_plain_cta,
    assert_displayable,
    audit_detections,
    audit_errors,
    detect_claim_spans,
    failing,
    final_audit,
    invalid_price_claim,
    rejected_audit,
    remove_failed_claims,
    safe_audit_error,
)
from content_gen.agents.caption_types import CaptionCandidate, CaptionSet
from content_gen.contracts.boundary import contract_registry
from content_gen.contracts.generated.internal.c6_claim_auditor_output_schema import (
    C6ClaimAuditorModelOutput,
)
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import Context, records
from content_gen.prompts.blocks.prices import render_prices
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import StructuredOutputError, call_structured
from content_gen.prompts.untrusted import contains_hidden_chars, neutralize, wrap_untrusted
from content_gen.prompts.views import compile_context

__all__ = [
    "C6Result",
    "assert_displayable",
    "audit_claims",
    "detect_claim_spans",
    "remove_failed_claims",
    "revision_lines",
]

_MODEL_SCHEMA = C6ClaimAuditorModelOutput.model_json_schema()
_AUDIT_REF = "https://elcode.dev/contracts/content/0.1.0/operations/generate_captions.result.schema.json#/$defs/audit"


@dataclass(frozen=True, slots=True)
class C6Result:
    audits: tuple[CaptionAudit, ...]
    passed: Mapping[str, bool]
    attempts: int
    rejected: frozenset[str] = frozenset()


def _task(
    template: str,
    captions: CaptionSet,
    detected: Mapping[str, tuple[DetectedSpan, ...]],
    aliases: Mapping[str, str],
    price_block: str,
    original: str | None,
    approved_ctas: Mapping[str, str],
) -> str:
    candidates: list[str] = []
    detections: list[str] = []
    for candidate in captions.candidates:
        angle = candidate.angle_id
        citations = [
            {"fact_id": aliases[c.fact_id], "text_span": c.text_span}
            for c in candidate.claims_used
            if c.fact_id in aliases
        ]
        sentences = "\n".join(
            f"Sentence {number}: "
            + wrap_untrusted("document", candidate.caption[start:end], attrs={"id": angle})
            for number, (start, end) in enumerate(sentence_ranges(candidate.caption), 1)
        )
        candidate_block = f"{neutralize(angle)}\n{sentences}\nclaims_used: " + wrap_untrusted(
            "note", json.dumps(citations, ensure_ascii=False)
        )
        if cta := approved_ctas.get(angle):
            candidate_block += "\napproved_cta: " + wrap_untrusted("note", cta)
        candidates.append(candidate_block)
        detections.extend(
            f"{neutralize(angle)}: #{index} ({s.type}) offsets {s.start}-{s.end} "
            + wrap_untrusted("document", s.span)
            for index, s in enumerate(detected[angle], 1)
        )
    return (
        template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(
            candidates="\n".join(candidates),
            detected_spans="\n".join(detections),
            brief_prices=price_block,
            original_caption=(
                wrap_untrusted("document", original, attrs={"id": "original"})
                if original is not None
                else "none"
            ),
        )
    )


def _recover_after_repair(
    raw: str,
    candidates: Mapping[str, CaptionCandidate],
    detected: Mapping[str, tuple[DetectedSpan, ...]],
    aliases: Mapping[str, str],
    prices: Sequence[BriefPrice],
    approved_ctas: Mapping[str, str],
) -> tuple[dict[str, Mapping[str, object]], frozenset[str]] | None:
    """Keep usable audits and mark angles that must be excluded after model repair."""
    try:
        parsed: object = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("audits"), list):
        return None
    if contains_hidden_chars(parsed):
        return None
    value = cast(dict[str, object], parsed)
    _normalize_receipts(value)
    rows = records(value["audits"])
    validator = Draft202012Validator(_MODEL_SCHEMA)
    if validator.is_valid(value):
        usable: dict[str, Mapping[str, object]] = {}
        rejected: set[str] = set()
        for angle, candidate in candidates.items():
            single = {angle: candidate}
            audit: dict[str, object] = {
                "audits": [row for row in rows if row["candidate"] == angle]
            }
            align_claim_spans(audit, single, approved_ctas)
            if audit_errors(
                audit,
                single,
                {angle: detected[angle]},
                aliases,
                prices,
                split_failing_atomic=True,
                missing_rejections=rejected,
            ) or not validator.is_valid(audit):
                rejected.add(angle)
            else:
                usable[angle] = records(audit["audits"])[0]
        return usable, frozenset(rejected)

    # Preserve the existing schema-error recovery for invalid brief-price receipts.
    audits: list[object] = []
    price_rejections: set[str] = set()
    for row in rows:
        if not isinstance(row_angle := row.get("candidate"), str):
            return None
        if any(span.type == "price" for span in detected.get(row_angle, ())) and any(
            claim.get("type") == "price" and invalid_price_claim(claim, prices)
            for claim in records(row.get("claims"))
        ):
            price_rejections.add(row_angle)
            audits.append({"candidate": row_angle, "claims": [], "pass": False})
        else:
            audits.append(row)
    value = {**value, "audits": audits}
    rejected_angles = frozenset(price_rejections)
    if not rejected_angles or not validator.is_valid(value):
        return None
    align_claim_spans(value, candidates, approved_ctas)
    if audit_errors(value, candidates, detected, aliases, prices, rejected_angles):
        return None
    return {
        str(a["candidate"]): a
        for a in records(value["audits"])
        if a["candidate"] not in rejected_angles
    }, rejected_angles


def _normalize_receipts(value: dict[str, object]) -> None:
    for audit in records(value.get("audits")):
        if not isinstance(audit, dict) or not isinstance(audit.get("claims"), list):
            continue
        claims = records(audit["claims"])
        # The final receipt independently derives pass from the vetted claims.
        audit.setdefault(
            "pass", all(claim.get("verdict") in ("supported", "belief_ok") for claim in claims)
        )
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            if claim.get("fix") == "keep":
                claim.setdefault("suggested_rewrite", None)
            verdict = claim.get("verdict")
            if claim.get("type") == "price" and verdict == "supported":
                if "fact_id" in claim and claim["fact_id"] is None:
                    del claim["fact_id"]
            elif verdict in ("unsupported", "partial", "belief_ok"):
                claim.setdefault("fact_id", None)
                if claim.get("type") == "price" and claim.get("price_index") is None:
                    claim.pop("price_index", None)


async def audit_claims(
    captions: CaptionSet,
    snapshot: Mapping[str, object],
    *,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
    prices: Sequence[BriefPrice] = (),
    original: str | None = None,
    projection: CaptionSet | None = None,
    approved_cta_id: str | None = None,
) -> C6Result:
    prompt = prompts.resolve(
        "caption.claim_auditor@1.8.0" if original is None else "caption.claim_auditor@1.9.0"
    )
    inp = RenderInput(snapshot, Selection())
    ctx = Context(inp)
    # The rewrite projection exempts inherited prices while preserving span offsets.
    audit_captions = captions if projection is None else projection
    candidates = {c.angle_id: c for c in audit_captions.candidates}
    detected = {angle: audit_detections(c) for angle, c in candidates.items()}
    if any(
        ctx.blocked_text(text)
        for c in candidates.values()
        for text in (c.angle_id, c.caption, *(claim.text_span for claim in c.claims_used))
    ):
        raise ValueError("Cannot audit a caption containing withheld text")
    approved_ctas: dict[str, str] = {}
    if approved_cta_id is not None:
        wording = next(
            (
                row.get("wording")
                for row in records(ctx.get("s4.ctas"))
                if row.get("id") == approved_cta_id
            ),
            None,
        )
        if isinstance(wording, str):
            approved_ctas = {
                angle: cta
                for angle, candidate in candidates.items()
                if candidate.cta_id == approved_cta_id
                and (cta := approved_plain_cta(candidate, wording)) is not None
            }
    # Budget an upper bound including all citations. Then narrow the task to
    # aliases actually emitted after budget trimming (never add new content).
    price_block = render_prices(prices, ctx)
    task = _task(
        prompt.user_template, captions, detected, ctx.fact_ids, price_block, original, approved_ctas
    )
    context = compile_context(
        "C6", inp, system_text=prompt.system_text, task=task, output_schema=_MODEL_SCHEMA
    )
    ledger = context.blocks["fact_ledger"]
    displayed = {row.display_id: row.real_id for row in ledger.candidates}
    public = {alias: ledger.aliases[alias] for alias in ledger.selectable_aliases}
    task = _task(
        prompt.user_template,
        captions,
        detected,
        {real: alias for alias, real in public.items()},
        price_block,
        original,
        approved_ctas,
    )
    messages = assemble(PromptParts(prompt, context.blocks, task, _MODEL_SCHEMA))
    call = models.resolve_call(prompt)
    rejected: frozenset[str] = frozenset()

    def semantic(value: dict[str, object]) -> list[str]:
        align_claim_spans(value, candidates, approved_ctas)
        return audit_errors(
            value, candidates, detected, displayed, prices, include_missing_ordinals=True
        )

    try:
        output = await call_structured(
            model,
            call,
            messages,
            _MODEL_SCHEMA,
            guided=models.endpoint(call.model_alias).supports_guided_json,
            normalize=_normalize_receipts,
            semantic=semantic,
            safe_semantic_error=safe_audit_error,
        )
        by_angle = {str(a["candidate"]): a for a in records(output.value["audits"])}
        attempts = output.attempts
    except StructuredOutputError as exc:
        recovered = _recover_after_repair(
            exc.raw_outputs[-1], candidates, detected, displayed, prices, approved_ctas
        )
        if recovered is None:
            raise
        by_angle, rejected = recovered
        attempts = exc.attempts
    statements = {str(f["fact_id"]): str(f["statement"]) for f in records(snapshot["fact_ledger"])}
    audits = tuple(
        rejected_audit(c, detected[angle])
        if angle not in by_angle
        else final_audit(by_angle[angle], c, detected[angle], public, statements)
        for angle, c in candidates.items()
    )
    validator = Draft202012Validator({"$ref": _AUDIT_REF}, registry=contract_registry())
    for audit in audits:
        validator.validate(audit)
    return C6Result(
        audits, {str(a["candidate"]): bool(a["pass"]) for a in audits}, attempts, rejected
    )


def revision_lines(result: C6Result) -> dict[str, list[str]]:
    return {
        str(a["candidate"]): [
            f'{a["candidate"]}: remove/rephrase "{str(c["span"])[:80]}": '
            f"{c['suggested_rewrite'] or 'Remove the claim.'}"
            for c in records(a["claims"])
            if failing(c)
        ]
        for a in result.audits
        if not a["pass"] and a["candidate"] not in result.rejected
    }
