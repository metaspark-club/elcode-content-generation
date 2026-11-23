"""Rewrite one caption/poster field; C4 and C6 gate the exact proposed posts."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from jsonschema import ValidationError as SchemaValidationError
from pydantic import ValidationError

from content_gen.agents.c4_checks import _NUMBER, first_sentence, price_tokens, without_urls
from content_gen.agents.c4_lint import LintContext, LintReport, lint
from content_gen.agents.c6_checks import field_citations
from content_gen.agents.c6_claims import C6Result, assert_displayable, audit_claims, revision_lines
from content_gen.agents.c8_checks import field_errors, has_hidden_chars, rewrite_audit_text
from content_gen.agents.c8_rewriter import C8Result, FieldRewriteInput, rewrite_field
from content_gen.agents.caption_types import CaptionCandidate, CaptionSet, ClaimUse
from content_gen.contracts.boundary import ContractViolation
from content_gen.operations.models import ErrorCode, OperationRecord, TerminalOutcome, failed
from content_gen.operations.requests import parse_content_request
from content_gen.operations.retry import QualityBudget, QualityBudgetExceeded
from content_gen.operations.runner import Pipeline, StageContext
from content_gen.operations.snapshot import SnapshotInputError, load_pinned_snapshot
from content_gen.pipelines.clarify import (
    ModelDeps,
    OperationOutput,
    failure,
    unsupported_language,
)
from content_gen.ports.embedding import EmbeddingPort
from content_gen.ports.model import ChatMessage, ModelCall, ModelPort, ModelResponse
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import Context, mapping, records, strings
from content_gen.prompts.structured import StructuredOutputError
from content_gen.prompts.untrusted import (
    apply_injection_findings,
    detect_instructions,
    wrap_untrusted,
)
from content_gen.prompts.views import DEFAULT_CAPS, ApproxTokenizer, ContextBudgetError


@dataclass(frozen=True)
class RewriteDeps(ModelDeps):
    embedder: EmbeddingPort


RewriteResult = OperationOutput


@dataclass(frozen=True)
class _RewritePriceAudit:
    model: ModelPort
    original: str
    documents: tuple[tuple[str, str], ...]

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        # C6 validates against the offset-preserving projection. Show the auditor
        # the full text so it can compare what each inherited price applies to.
        user = messages[1]
        content = user.content
        for projected, proposed in self.documents:
            content = content.replace(projected, proposed, 1)
        comparison = (
            "Compare each proposed caption with the original below. An unchanged price outside "
            "the edited field is inherited and needs no claim row or price_index if its meaning "
            "is preserved. If the edit changes what it applies to, its scope, or its terms, "
            'report an unsupported claim of type "other" with the verbatim edited words as '
            "its span and null fact_id. Apply the usual audit rules to all other claims.\n"
            + wrap_untrusted("document", self.original, attrs={"id": "original"})
        )
        content = content.replace("\n</task>", f"\n{comparison}\n</task>", 1)
        tokenizer = ApproxTokenizer()
        if tokenizer.count(messages[0].content) + tokenizer.count(content) > DEFAULT_CAPS["total"]:
            raise ContextBudgetError("Original and proposed captions exceed the C6 context budget")
        return await self.model.chat(
            call, (messages[0], replace(user, content=content), *messages[2:]), json_schema
        )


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


def _field_number_uncited(
    post: CaptionCandidate, start: int, end: int, ids: frozenset[str]
) -> bool:
    if any(token.start < end and start < token.end for token in price_tokens(post.caption)):
        return True
    # C4's finding is caption-wide and carries no offsets. Use its own matcher,
    # retaining boundary-crossing measures and masking URLs without shifting spans.
    covered = [
        m.span()
        for c in post.claims_used
        if c.fact_id in ids and c.text_span.strip()
        for m in re.finditer(re.escape(c.text_span), post.caption)
    ]
    return any(
        m.start() < end
        and start < m.end()
        and not any(a <= m.start() and m.end() <= b for a, b in covered)
        for m in _NUMBER.finditer(without_urls(post.caption))
    )


def _field_lint(
    inp: FieldRewriteInput,
    draft: C8Result,
    posts: CaptionSet,
    report: LintReport,
    prefix: str,
    suffix: str,
) -> tuple[C8Result, list[str]]:
    options = []
    errors = []
    for i, (option, post, check) in enumerate(
        zip(draft.options, posts.candidates, report.results, strict=True), 1
    ):
        fixed = check.fixed.caption
        start, end = len(prefix), len(fixed) - len(suffix)
        if start > end or not fixed.startswith(prefix) or not fixed.endswith(suffix):
            errors.append(f"Option {i}: lint would change text outside the requested field.")
            continue
        options.append(option.model_copy(update={"text": fixed[start:end]}))
        for issue in check.hard:
            if inp.target_kind == "caption":
                if issue.code == "near_duplicate":
                    continue
                if issue.code == "unsupported_number" and not (
                    _field_number_uncited(post, start, start + len(option.text), draft.fact_ids)
                    or _field_number_uncited(check.fixed, start, end, draft.fact_ids)
                ):
                    continue
            errors.append(f"Option {i}: {issue.code}: {issue.message}")
    if not errors:
        errors.extend(
            field_errors(
                {"options": [o.model_dump() for o in options]},
                inp.current_text,
                inp.max_chars,
                draft.fact_ids,
            )
        )
    return replace(draft, options=tuple(options)), errors


def _ready(
    draft: C8Result,
    posts: CaptionSet,
    audited_posts: CaptionSet,
    report: LintReport,
    audit: C6Result,
    warnings: tuple[str, ...],
    start: int,
) -> RewriteResult:
    options = []
    lints = []
    audits = []
    for index, (option, post, audited_post, checked, receipt) in enumerate(
        zip(
            draft.options,
            posts.candidates,
            audited_posts.candidates,
            report.results,
            audit.audits,
            strict=True,
        ),
        1,
    ):
        if checked.fixed.caption != post.caption or checked.angle_id != post.angle_id:
            return failure("invalid_output", f"Option {index} requires a matching lint")
        assert_displayable(audited_post, receipt)
        claims = records(receipt["claims"])
        citations = field_citations(
            post.caption, audited_post.caption, claims, start, len(option.text)
        )
        if citations is None:
            return failure("invalid_output", f"Option {index}: audit must cite verbatim post text.")
        if any(
            not any(c.fact_id == d.fact_id and d.text_span in c.text_span for c in citations)
            for d in option.claims_used
        ):
            return failure(
                "invalid_output", f"Option {index}: declared citation lacks matching audit support."
            )
        options.append(
            {
                **option.model_dump(),
                "claims_used": [
                    {"fact_id": c.fact_id, "text_span": c.text_span} for c in citations
                ],
            }
        )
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
        "options": options,
        "warnings": list(warnings),
        "audits": audits,
        "lint": lints,
    }
    return RewriteResult("ready", output, warnings=warnings)


async def _checked_rewrite(
    inp: FieldRewriteInput, snapshot: Mapping[str, object], deps: RewriteDeps, ctx: StageContext
) -> RewriteResult:
    prefix, _, suffix = (
        inp.caption.partition(inp.current_text) if inp.target_kind == "caption" else ("", "", "")
    )
    fields = mapping(snapshot.get("fields"))
    cta_id = None
    warnings: tuple[str, ...] = ()
    if inp.field_role == "cta":
        ctas = records(fields.get("s4.ctas"))
        if not ctas:
            return failure("invalid_request", "A CTA rewrite requires a snapshot CTA")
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

    async def verify(posts: CaptionSet, audited_posts: CaptionSet) -> C6Result:
        documents = tuple(
            (
                wrap_untrusted("document", projected.caption, attrs={"id": post.angle_id}),
                wrap_untrusted("document", post.caption, attrs={"id": post.angle_id}),
            )
            for post, projected in zip(posts.candidates, audited_posts.candidates, strict=True)
            if post.caption != projected.caption
        )
        return await deps.call(
            ctx,
            "audit",
            lambda model: audit_claims(
                audited_posts,
                snapshot,
                model=_RewritePriceAudit(model, inp.caption, documents) if documents else model,
                prompts=deps.prompts,
                models=deps.models,
            ),
        )

    budget = QualityBudget(1)
    revision = None
    done = 1
    while True:
        await ctx.stage("rewrite", done, 3)
        try:
            draft = await rewrite(revision)
        except ValidationError:
            return failure("invalid_output", "Invalid field rewrite options")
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
        draft, errors = _field_lint(inp, draft, posts, report, prefix, suffix)
        if not errors:
            posts = _posts(inp, draft, cta_id)
            done = 3
            await ctx.stage("audit", done, 3)
            scope = Context(RenderInput(snapshot, Selection()))
            if any(
                scope.blocked_text(text)
                for post in posts.candidates
                for text in (post.caption, *(c.text_span for c in post.claims_used))
            ):
                return failure("invalid_output", "Cannot audit withheld text")
            audited_posts = posts
            if inp.target_kind == "caption":
                audited_posts = replace(
                    posts,
                    candidates=tuple(
                        replace(
                            post,
                            caption=rewrite_audit_text(inp.caption, inp.current_text, option.text),
                        )
                        for post, option in zip(posts.candidates, draft.options, strict=True)
                    ),
                )
                if audited_posts != posts and scope.blocked_text(inp.caption):
                    return failure("invalid_output", "Cannot audit withheld text")
            try:
                audit = await verify(posts, audited_posts)
            except ContextBudgetError as exc:
                return failure("invalid_output", str(exc))
            except SchemaValidationError:
                return failure("invalid_output", "Invalid claim audit")
            if all(audit.passed.values()):
                result = _ready(
                    draft,
                    posts,
                    audited_posts,
                    report,
                    audit,
                    warnings + draft.warnings,
                    len(prefix),
                )
                if result.output is not None:
                    return result
                revision = result.error_message
            else:
                revision = "\n".join(
                    line for lines in revision_lines(audit).values() for line in lines
                )
        else:
            revision = "\n".join(errors)
        try:
            budget.spend()
        except QualityBudgetExceeded:
            return failure("invalid_output", revision or "Invalid field rewrite")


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
        return failure("invalid_request", "Snapshot brand does not match the request")
    try:
        parse_content_request(request)
        inp = FieldRewriteInput.model_validate(
            {key: value for key, value in raw.items() if key != "snapshot"}
        )
    except (ContractViolation, ValidationError):
        return failure("invalid_request", "Invalid field rewrite request")
    if has_hidden_chars(inp.caption) or has_hidden_chars(inp.current_text):
        return failure("invalid_request", "Caption and field must not contain hidden characters")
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
        result = failure("invalid_output", str(exc))
    flagged = apply_injection_findings({"warnings": list(result.warnings)}, findings)
    warnings = strings(flagged["warnings"])
    output = {**result.output, "warnings": warnings} if result.output is not None else None
    return replace(
        result,
        output=output,
        injection_suspected=flagged.get("injection_suspected") is True,
        warnings=tuple(warnings),
    )


def make_rewrite_caption_field_pipeline(deps: RewriteDeps) -> Pipeline:
    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        try:
            snapshot = load_pinned_snapshot(record.request)
        except SnapshotInputError as exc:
            return failed(ErrorCode.INVALID_REQUEST, str(exc))
        return (await run_rewrite_caption_field(record.request, snapshot, deps, ctx)).to_outcome()

    return pipeline
