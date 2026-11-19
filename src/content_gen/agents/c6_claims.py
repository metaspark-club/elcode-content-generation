"""C6 verifies captions against the rendered ledger; C3 retry policy belongs to the graph."""

import json
from collections.abc import Mapping
from dataclasses import dataclass

from jsonschema import Draft202012Validator

from content_gen.agents.c6_checks import (
    CaptionAudit,
    DetectedSpan,
    assert_displayable,
    audit_detections,
    audit_errors,
    detect_claim_spans,
    failing,
    final_audit,
    remove_failed_claims,
)
from content_gen.agents.caption_types import CaptionSet
from content_gen.contracts.boundary import contract_registry
from content_gen.contracts.generated.internal.c6_claim_auditor_output_schema import (
    C6ClaimAuditorModelOutput,
)
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import Context, records
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import call_structured
from content_gen.prompts.untrusted import neutralize, wrap_untrusted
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


def _task(
    template: str,
    captions: CaptionSet,
    detected: Mapping[str, tuple[DetectedSpan, ...]],
    aliases: Mapping[str, str],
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
        document = wrap_untrusted("document", candidate.caption, attrs={"id": angle})
        candidates.append(
            f"{neutralize(angle)} | {document} | claims_used: "
            + wrap_untrusted("note", json.dumps(citations, ensure_ascii=False))
        )
        detections.extend(
            f"{neutralize(angle)}: #{index} ({s.type}) offsets {s.start}-{s.end} "
            + wrap_untrusted("document", s.span)
            for index, s in enumerate(detected[angle], 1)
        )
    return (
        template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(candidates="\n".join(candidates), detected_spans="\n".join(detections))
    )


async def audit_claims(
    captions: CaptionSet,
    snapshot: Mapping[str, object],
    *,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
) -> C6Result:
    prompt = prompts.resolve("caption.claim_auditor@1.0.0")
    inp = RenderInput(snapshot, Selection())
    ctx = Context(inp)
    candidates = {c.angle_id: c for c in captions.candidates}
    detected = {angle: audit_detections(c) for angle, c in candidates.items()}
    if any(
        ctx.blocked_text(text)
        for c in candidates.values()
        for text in (c.angle_id, c.caption, *(claim.text_span for claim in c.claims_used))
    ):
        raise ValueError("Cannot audit a caption containing withheld text")
    # Budget an upper bound including all citations. Then narrow the task to
    # aliases actually emitted after budget trimming (never add new content).
    task = _task(prompt.user_template, captions, detected, ctx.fact_ids)
    context = compile_context(
        "C6", inp, system_text=prompt.system_text, task=task, output_schema=_MODEL_SCHEMA
    )
    ledger = context.blocks["fact_ledger"]
    displayed = {row.display_id: row.real_id for row in ledger.candidates}
    public = {alias: ledger.aliases[alias] for alias in ledger.selectable_aliases}
    task = _task(
        prompt.user_template, captions, detected, {real: alias for alias, real in public.items()}
    )
    messages = assemble(PromptParts(prompt, context.blocks, task, _MODEL_SCHEMA))
    call = models.resolve_call(prompt)
    output = await call_structured(
        model,
        call,
        messages,
        _MODEL_SCHEMA,
        guided=models.endpoint(call.model_alias).supports_guided_json,
        semantic=lambda v: audit_errors(v, candidates, detected, displayed),
    )
    by_angle = {str(a["candidate"]): a for a in records(output.value["audits"])}
    statements = {str(f["fact_id"]): str(f["statement"]) for f in records(snapshot["fact_ledger"])}
    audits = tuple(
        final_audit(by_angle[angle], c, detected[angle], public, statements)
        for angle, c in candidates.items()
    )
    validator = Draft202012Validator({"$ref": _AUDIT_REF}, registry=contract_registry())
    for audit in audits:
        validator.validate(audit)
    return C6Result(audits, {str(a["candidate"]): bool(a["pass"]) for a in audits}, output.attempts)


def revision_lines(result: C6Result) -> dict[str, list[str]]:
    return {
        str(a["candidate"]): [
            f'{a["candidate"]}: remove/rephrase "{str(c["span"])[:80]}": '
            f"{c['suggested_rewrite'] or 'Remove the claim.'}"
            for c in records(a["claims"])
            if failing(c)
        ]
        for a in result.audits
        if not a["pass"]
    }
