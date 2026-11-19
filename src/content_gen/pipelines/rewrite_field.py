"""Rewrite one caption/poster field; C4 and C6 gate the exact proposed posts."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from pydantic import ValidationError

from content_gen.agents.c4_checks import first_sentence
from content_gen.agents.c4_lint import LintContext, LintReport, lint
from content_gen.agents.c6_claims import C6Result, assert_displayable, audit_claims, revision_lines
from content_gen.agents.c8_rewriter import C8Result, FieldRewriteInput, rewrite_field
from content_gen.agents.caption_types import CaptionCandidate, CaptionSet, ClaimUse
from content_gen.contracts.boundary import ContractViolation, validate_payload
from content_gen.operations.retry import QualityBudget, QualityBudgetExceeded
from content_gen.operations.runner import StageContext
from content_gen.pipelines.clarify import (
    ModelDeps,
    OperationOutput,
    failure,
    output_validator,
    unsupported_language,
)
from content_gen.ports.embedding import EmbeddingPort
from content_gen.prompts.blocks import Selection
from content_gen.prompts.blocks.core import mapping, records, strings
from content_gen.prompts.structured import StructuredOutputError
from content_gen.prompts.untrusted import apply_injection_findings, detect_instructions


@dataclass(frozen=True)
class RewriteDeps(ModelDeps):
    embedder: EmbeddingPort


RewriteResult = OperationOutput


def _posts(inp: FieldRewriteInput, draft: C8Result, cta_id: str | None) -> CaptionSet:
    candidates = []
    for index, option in enumerate(draft.options, 1):
        post = (
            inp.caption.replace(inp.current_text, option.text, 1)
            if inp.target_kind == "caption"
            else option.text
        )
        candidates.append(
            CaptionCandidate(
                angle_id=f"A{index}",
                title="",
                hook=first_sentence(post) if cta_id else option.text,
                caption=post,
                cta=option.text if cta_id else None,
                cta_id=cta_id,
                hashtags=(),
                claims_used=tuple(ClaimUse(c.fact_id, c.text_span) for c in option.claims_used),
                assumptions=(),
                language=inp.language,
                char_count=len(post),
            )
        )
    return CaptionSet(tuple(candidates), (), ())


def _ready(
    draft: C8Result,
    posts: CaptionSet,
    report: LintReport,
    audit: C6Result,
    warnings: tuple[str, ...],
) -> RewriteResult:
    lints = []
    audits = []
    for index, (post, checked, receipt) in enumerate(
        zip(posts.candidates, report.results, audit.audits, strict=True), 1
    ):
        if checked.hard or checked.angle_id != post.angle_id:
            return failure("output_invalid", f"Option {index} requires a passing lint")
        assert_displayable(post, receipt)
        audits.append({**receipt, "candidate": str(index)})
        lints.append(
            {
                "option_index": index,
                "pass": True,
                "findings": [
                    {"code": issue.code, "message": issue.message, "severity": "soft"}
                    for issue in checked.soft
                ],
            }
        )
    output = {
        "options": [o.model_dump() for o in draft.options],
        "warnings": list(warnings),
        "audits": audits,
        "lint": lints,
    }
    return RewriteResult("ready", output, warnings=warnings)


async def _checked_rewrite(
    inp: FieldRewriteInput, snapshot: Mapping[str, object], deps: RewriteDeps, ctx: StageContext
) -> RewriteResult:
    if inp.target_kind == "caption" and (
        inp.current_text not in inp.caption
        or inp.caption.find(inp.current_text) != inp.caption.rfind(inp.current_text)
    ):
        return failure("invalid_input", "The original field must occur exactly once in the caption")
    fields = mapping(snapshot.get("fields"))
    cta_id = None
    warnings: tuple[str, ...] = ()
    if inp.field_role == "cta":
        ctas = records(fields.get("s4.ctas"))
        if not ctas:
            return failure("invalid_input", "A CTA rewrite requires a snapshot CTA")
        match = next((cta for cta in ctas if cta["wording"] == inp.current_text), None)
        if match is None:
            warnings = ("Original CTA not found; using the first snapshot CTA.",)
        cta_id = str((match or ctas[0])["id"])

    async def rewrite(revision: str | None) -> C8Result:
        return await deps.call(
            ctx,
            "rewrite",
            lambda model: rewrite_field(
                inp,
                snapshot,
                model=model,
                prompts=deps.prompts,
                models=deps.models,
                revision_instructions=revision,
            ),
        )

    async def verify(posts: CaptionSet) -> C6Result:
        return await deps.call(
            ctx,
            "audit",
            lambda model: audit_claims(
                posts, snapshot, model=model, prompts=deps.prompts, models=deps.models
            ),
        )

    budget = QualityBudget(1)
    revision = None
    done = 1
    while True:
        await ctx.stage("rewrite", done, 3)
        draft = await rewrite(revision)
        done = max(done, 2)
        await ctx.stage("lint", done, 3)
        posts = _posts(inp, draft, cta_id)
        lint_ctx = LintContext(
            fields,
            Selection().platform,
            cta_id is not None,
            [str(p["first_line"]) for p in records(snapshot.get("recent_posts"))],
            draft.fact_ids,
        )
        report = await lint(posts, lint_ctx, deps.embedder)
        if report.passed:
            done = 3
            await ctx.stage("audit", done, 3)
            # C4 also proposes soft auto-fixes. Audit the original splice, not the
            # fixed caption: no part outside the requested field may be changed.
            audit = await verify(posts)
            if all(audit.passed.values()):
                return _ready(draft, posts, report, audit, warnings + draft.warnings)
            revision = "\n".join(line for lines in revision_lines(audit).values() for line in lines)
        else:
            revision = "\n".join(
                f"Option {i}: {issue.code}: {issue.message}"
                for i, checked in enumerate(report.results, 1)
                for issue in checked.hard
            )
        try:
            budget.spend()
        except QualityBudgetExceeded:
            return failure("output_invalid", revision)


async def run_rewrite_caption_field(
    request: Mapping[str, object],
    snapshot: Mapping[str, object],
    deps: RewriteDeps,
    ctx: StageContext,
) -> RewriteResult:
    raw = mapping(request.get("input"))
    if "language" in raw and raw["language"] != "en":
        return unsupported_language()
    if not request.get("brand_id") or request["brand_id"] != snapshot.get("brand_id"):
        return failure("invalid_input", "Snapshot brand does not match the request")
    try:
        validate_payload("schemas/operations/rewrite_caption_field.request.schema.json", request)
        inp = FieldRewriteInput.model_validate(raw)
    except (ContractViolation, ValidationError):
        return failure("invalid_input", "Invalid field rewrite request")
    ctx.provenance.pin_snapshot(snapshot.get("package_version"), snapshot.get("content_hash"))
    findings = [
        finding
        for ref, text in (
            ("comment", inp.comment),
            ("current_text", inp.current_text),
            ("caption", inp.caption),
        )
        if (finding := detect_instructions(ref, text))
    ]
    try:
        result = await _checked_rewrite(inp, snapshot, deps, ctx)
    except StructuredOutputError as exc:
        result = failure("output_invalid", str(exc))
    except ValueError:
        # C6 can refuse to audit withheld text or reject an invalid display receipt.
        result = failure("output_invalid", "The field rewrite could not be validated")
    flagged = apply_injection_findings({"warnings": list(result.warnings)}, findings)
    warnings = strings(flagged["warnings"])
    output = {**result.output, "warnings": warnings} if result.output is not None else None
    if output is not None and not output_validator("rewrite_caption_field").is_valid(output):
        return failure("output_invalid", "Invalid field rewrite output")
    return replace(
        result,
        output=output,
        injection_suspected=flagged.get("injection_suspected") is True,
        warnings=tuple(warnings),
    )
