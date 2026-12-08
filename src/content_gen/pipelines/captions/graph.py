"""Doc 12 C0-C7, inside a single operation (#65 / decision #28)."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from statistics import fmean
from typing import Literal, Protocol, cast

from jsonschema import Draft202012Validator, ValidationError
from langgraph.graph import END, START, StateGraph

from content_gen.agents.c0_intent import C0Result, build_button_request, parse_intent
from content_gen.agents.c1_strategist import plan_post
from content_gen.agents.c2_evidence import select_evidence
from content_gen.agents.c3_checks import opening_words
from content_gen.agents.c3_copywriter import C3Result, write_captions
from content_gen.agents.c4_lint import LintContext, LintReport, lint
from content_gen.agents.c5_voice import C5Result, best_effort, critique_voice
from content_gen.agents.c6_checks import audited_caption_citations
from content_gen.agents.c6_claims import (
    C6Result,
    assert_displayable,
    audit_claims,
    remove_failed_claims,
    revision_lines,
)
from content_gen.agents.c7_rank import VoiceScore, rank_and_pick
from content_gen.agents.caption_types import CaptionSet
from content_gen.contracts.boundary import contract_registry
from content_gen.operations.caption_result import _caption_uses_match, caption_audit_receipts
from content_gen.operations.provenance import RecordingModelPort
from content_gen.operations.retry import RetryingModelPort
from content_gen.operations.runner import StageContext
from content_gen.ports.model import ModelPort
from content_gen.prompts.blocks.core import mapping, records, strings
from content_gen.prompts.structured import StructuredOutputError, StructuredResult
from content_gen.prompts.untrusted import (
    InjectionFinding,
    apply_injection_findings,
    detect_instructions,
)

from .state import (
    CaptionGraphDeps,
    CaptionGraphResult,
    CaptionRequest,
    CaptionState,
    CaptionUpdate,
    CriticRound,
    RunProgress,
)

_STAGES = ("intent", "strategist", "evidence", "copywriter", "lint", "critics", "rank")
_OUTPUT_REF = (
    "https://elcode.dev/contracts/content/0.1.0/operations/"
    "generate_captions.result.schema.json#/properties/output"
)


@dataclass(frozen=True)
class CaptionGraphOutcome(CaptionGraphResult):
    receipts: dict[str, str] = field(default_factory=dict)


@cache
def _output_validator() -> Draft202012Validator:
    return Draft202012Validator({"$ref": _OUTPUT_REF}, registry=contract_registry())


class _Validated(Protocol):
    @property
    def attempts(self) -> int: ...


async def _parallel[A, B](first: Awaitable[A], second: Awaitable[B]) -> tuple[A, B]:
    left, right = asyncio.ensure_future(first), asyncio.ensure_future(second)
    try:
        return await asyncio.gather(left, right)
    finally:
        # On error, settle both tasks (including provenance) before leaving the node.
        for task in (left, right):
            if not task.done() and not (isinstance(task, asyncio.Task) and task.cancelling()):
                task.cancel()
        await asyncio.gather(left, right, return_exceptions=True)


async def _capture_invalid[T](call: Awaitable[T]) -> T | StructuredOutputError:
    try:
        return await call
    except StructuredOutputError as exc:
        return exc


def _ledger_fact_ids(snapshot: Mapping[str, object]) -> set[object]:
    return {row["fact_id"] for row in records(snapshot.get("fact_ledger"))}


def _carry_lint_passes(revised: C3Result, previous: LintReport) -> C3Result:
    """Keep an already clean angle when repairing another angle's lint failure."""
    facts = frozenset(revised.fact_aliases.values())
    kept = {
        row.angle_id: row.fixed
        for row in previous.results
        if not row.hard and all(claim.fact_id in facts for claim in row.fixed.claims_used)
    }
    if not kept:
        return revised
    suggestions = {candidate.angle_id: candidate for candidate in revised.captions.candidates}
    candidates = tuple(
        kept.get(row.angle_id, suggestions[row.angle_id]) for row in previous.results
    )
    # The combined set still has to satisfy C3's distinct openings. If it
    # cannot, use the independently validated complete revision and re-lint it.
    if len({opening_words(candidate.caption) for candidate in candidates}) != len(candidates):
        return revised
    return replace(revised, captions=replace(revised.captions, candidates=candidates))


def _find_injections(request: CaptionRequest) -> list[InjectionFinding]:
    sources = [
        ("user request", request.request_text or ""),
        ("revision instructions", request.revision_instructions or ""),
    ]
    retrieval = mapping(request.snapshot.get("retrieval_candidates"))
    for passage in records(retrieval.get("passages")):
        sources.append((str(passage["passage_id"]), str(passage["text"])))
    return [finding for ref, text in sources if (finding := detect_instructions(ref, text))]


class _CaptionGraph:
    def __init__(self, request: CaptionRequest, deps: CaptionGraphDeps, ctx: StageContext) -> None:
        self.request = request
        self.snapshot = request.snapshot
        self.deps = deps
        self.ctx = ctx

    async def _stage(self, state: CaptionState, name: str) -> None:
        progress = state["progress"]
        # Retrying an earlier node must not move the UI progress backwards.
        done = max(progress.done, _STAGES.index(name) + 1)
        await self.ctx.stage(name, done, len(_STAGES))
        progress.done = done
        progress.stages.append(name)

    async def _call[T: _Validated](
        self, node: str, invoke: Callable[[ModelPort], Awaitable[T]]
    ) -> T:
        recorder = self.ctx.provenance
        model = RetryingModelPort(
            RecordingModelPort(self.deps.model, recorder, node=node, checkpoint=self.ctx.checkpoint)
        )
        async with recorder.logical_call():
            try:
                result = await invoke(model)
            except StructuredOutputError as exc:
                recorder.record_validation(node, exc)
                raise
            if result.attempts:
                # The agents return validated domain values rather than raw responses.
                # The recorder only needs a success marker and the validation attempt count.
                recorder.record_validation(node, StructuredResult({}, result.attempts, (), ()))
        return result

    async def intent(self, state: CaptionState) -> CaptionUpdate:
        await self._stage(state, "intent")
        request = self.request
        if request.button is not None:
            button = request.button
            pillar = button.get("pillar_id")
            if not pillar:
                return {"result": _invalid_request("Button request requires a pillar_id")}
            try:
                built = build_button_request(
                    self.snapshot,
                    platform=request.platform,
                    pillar_id=pillar,
                    campaign_id=button.get("campaign_id"),
                    segment_id=button.get("segment_id"),
                    objective_id=button.get("objective_id"),
                    cta_id=button.get("cta_id"),
                )
            except ValueError:
                return {
                    "result": _invalid_request("Button selection is outside the snapshot scope")
                }
            return {"intent": C0Result("ready", built.intent, None, [], [], 0)}

        result = await self._call(
            "intent",
            lambda model: parse_intent(
                request.request_text or "",
                self.snapshot,
                model=model,
                prompts=self.deps.prompts,
                models=self.deps.models,
            ),
        )
        if result.status == "clarify":
            return {"result": CaptionGraphOutcome("clarify", {"intent": result.intent})}
        if result.status == "unsupported_language":
            return {
                "result": CaptionGraphOutcome(
                    "unsupported_language",
                    error_code="unsupported_language",
                    error_message="Only English caption requests are supported",
                )
            }
        return {"intent": result}

    def _platform(self, state: CaptionState) -> str:
        return str(state["intent"].intent["platform"])

    async def strategist(self, state: CaptionState) -> CaptionUpdate:
        await self._stage(state, "strategist")
        retrieved = mapping(self.snapshot.get("retrieval_candidates"))
        fact_ids = tuple(str(fact["fact_id"]) for fact in records(retrieved.get("facts")))
        intent = state["intent"]
        plan = await self._call(
            "strategist",
            lambda model: plan_post(
                intent.intent,
                self.snapshot,
                model=model,
                prompts=self.deps.prompts,
                models=self.deps.models,
                selection_fact_ids=fact_ids,
            ),
        )
        needs = list(dict.fromkeys((*intent.needs_input, *plan.needs_input)))
        return {
            "plan": replace(plan, brief={**plan.brief, "needs_input": needs}, needs_input=needs)
        }

    async def evidence(self, state: CaptionState) -> CaptionUpdate:
        await self._stage(state, "evidence")
        result = await self._call(
            "evidence",
            lambda model: select_evidence(
                state["plan"].brief,
                self.snapshot,
                platform=self._platform(state),
                model=model,
                prompts=self.deps.prompts,
                models=self.deps.models,
            ),
        )
        return {"evidence": result}

    async def copywriter(self, state: CaptionState) -> CaptionUpdate:
        await self._stage(state, "copywriter")
        revision = state.get("revision")
        draft_to_revise = state["draft"].captions.candidates if revision else None
        result = await self._call(
            "copywriter",
            lambda model: write_captions(
                state["plan"].brief,
                state["evidence"],
                self.snapshot,
                platform=self._platform(state),
                model=model,
                prompts=self.deps.prompts,
                models=self.deps.models,
                previous=self.request.previous if draft_to_revise is None else None,
                draft_to_revise=draft_to_revise,
                revision_instructions=revision or self.request.revision_instructions,
                user_request=self.request.request_text,
                prices=state["prices"],
            ),
        )
        if state.get("revision_loop") == "lint":
            result = _carry_lint_passes(result, state["lint"])
        return {"draft": result, "revision": None, "revision_loop": None}

    def _lint_context(self, state: CaptionState) -> LintContext:
        return LintContext.from_snapshot(
            self.snapshot,
            platform=self._platform(state),
            cta_required=state["plan"].brief["cta_id"] is not None,
            fact_ids=frozenset(state["draft"].fact_aliases.values()),
            prices=state["prices"],
        )

    async def lint(self, state: CaptionState) -> CaptionUpdate:
        await self._stage(state, "lint")
        report = await lint(state["draft"].captions, self._lint_context(state), self.deps.embedder)
        if report.revision_instructions and state["progress"].try_revision("lint"):
            return {
                "lint": report,
                "revision": report.revision_instructions,
                "revision_loop": "lint",
            }
        return {"lint": report}

    async def _audit(self, state: CaptionState, captions: CaptionSet) -> C6Result:
        return await self._call(
            "claim_auditor",
            lambda model: audit_claims(
                captions,
                self.snapshot,
                model=model,
                prompts=self.deps.prompts,
                models=self.deps.models,
                prices=state["prices"],
                approved_cta_id=cast(str | None, state["plan"].brief["cta_id"]),
            ),
        )

    async def _critique(self, state: CaptionState, captions: CaptionSet) -> C5Result:
        return await self._call(
            "voice_critic",
            lambda model: critique_voice(
                captions,
                state["plan"].brief,
                self.snapshot,
                platform=self._platform(state),
                model=model,
                prompts=self.deps.prompts,
                models=self.deps.models,
            ),
        )

    async def critics(self, state: CaptionState) -> CaptionUpdate:
        await self._stage(state, "critics")
        report = state["lint"]
        captions = replace(
            state["draft"].captions,
            candidates=tuple(item.fixed for item in report.results),
        )
        voice, claims = await _parallel(
            self._critique(state, captions), self._audit(state, captions)
        )
        current = CriticRound(captions, report, voice, claims)
        history = (*state.get("history", ()), current)
        claim_fixes = revision_lines(claims)
        fixes: list[str] = []
        for candidate in captions.candidates:
            angle = candidate.angle_id
            fixes.extend(claim_fixes.get(angle, ()))
            if not voice.passed[angle]:
                fixes.extend(
                    voice.revision_lines.get(angle)
                    or [f"{angle}: Improve the caption against the brand voice rubric."]
                )
        if fixes and state["progress"].try_revision("critics"):
            return {"history": history, "revision": "\n".join(fixes), "revision_loop": "critics"}
        if not fixes and len(current.eligible()) >= 2:
            return {"settled": current, "prior_audits": [], "warnings": []}

        return await self._settle_round(state, history)

    async def _settle_round(
        self, state: CaptionState, history: tuple[CriticRound, ...]
    ) -> CaptionUpdate:
        # Try drafts in original C5 score order, but only choose a draft if it
        # can actually ship after removal, re-lint, and fresh checks on edits.
        by_voice = sorted(
            history,
            key=lambda draft: fmean(cast(int, score["overall"]) for score in draft.voice.scores),
            reverse=True,
        )
        latest = history[-1]
        fallback: CaptionUpdate | None = None
        for draft in by_voice:
            if draft is not latest and len(draft.eligible()) < 2:
                continue
            settled, prior, warnings = await self._resolve_claims(state, draft)
            update: CaptionUpdate = {
                "settled": settled,
                "prior_audits": prior,
                "warnings": warnings,
            }
            if sum(settled.claims.passed[angle] for angle in settled.eligible()) >= 2:
                return update
            if draft is latest:
                fallback = update
        # No round can ship: let C7 report the latest draft's exclusion reasons.
        assert fallback is not None
        return fallback

    async def _resolve_claims(
        self, state: CaptionState, chosen: CriticRound
    ) -> tuple[CriticRound, list[dict[str, object]], list[str]]:
        audits = {str(a["candidate"]): a for a in chosen.claims.audits}
        eligible = chosen.eligible()
        candidates = []
        edited: set[str] = set()
        prior: list[dict[str, object]] = []
        warnings: list[str] = []
        lint_context = self._lint_context(state)
        for candidate in chosen.captions.candidates:
            angle = candidate.angle_id
            if (
                angle in eligible
                and not chosen.claims.passed[angle]
                and angle not in chosen.claims.rejected
            ):
                prior.append(dict(audits[angle]))
                removed = remove_failed_claims(
                    candidate, audits[angle], cta_required=lint_context.cta_required
                )
                warnings.extend(removed.warnings)
                if removed.candidate is not None and removed.requires_reaudit:
                    edited.add(angle)
                    candidate = removed.candidate
            # A dropped angle keeps its failing audit. It is never rescued by a
            # later full-set audit, even if that audit changes its verdict.
            candidates.append(candidate)
        if not edited:
            return chosen, prior, warnings

        edited_set = replace(chosen.captions, candidates=tuple(candidates))
        await self._stage(state, "lint")
        relint = await lint(edited_set, lint_context, self.deps.embedder)
        # Lint's changes must precede audit. Only apply fixes to edited text,
        # retaining earlier hard lint failures on the unedited candidates.
        checked = tuple(
            new
            if old.angle_id in edited
            else replace(old, hard=tuple(dict.fromkeys((*old.hard, *new.hard))))
            for old, new in zip(chosen.lint.results, relint.results, strict=True)
        )
        final_set = replace(edited_set, candidates=tuple(item.fixed for item in checked))
        voice = chosen.voice
        if any(item.angle_id in edited and not item.hard for item in checked):
            await self._stage(state, "critics")
            fresh_voice, reaudit = await _parallel(
                _capture_invalid(self._critique(state, final_set)),
                _capture_invalid(self._audit(state, final_set)),
            )
            if isinstance(reaudit, StructuredOutputError):
                # Retain original audits: edited angles were already failing,
                # and unchanged passing angles still have valid receipts.
                warnings.append("claim re-audit failed for edited captions")
            else:
                if isinstance(fresh_voice, StructuredOutputError):
                    raise fresh_voice
                for audit in reaudit.audits:
                    angle = str(audit["candidate"])
                    if angle in edited or audits[angle]["pass"] is True:
                        audits[angle] = audit
                fresh_scores = {str(score["candidate"]): score for score in fresh_voice.scores}
                voice = replace(
                    voice,
                    scores=tuple(
                        fresh_scores[str(score["candidate"])]
                        if score["candidate"] in edited
                        else score
                        for score in voice.scores
                    ),
                    passed={
                        **voice.passed,
                        **{angle: fresh_voice.passed[angle] for angle in edited},
                    },
                )
        landed = tuple(audits.values())
        claims = replace(
            chosen.claims,
            audits=landed,
            passed={str(a["candidate"]): a["pass"] is True for a in landed},
        )
        report = replace(relint, results=checked)
        return (
            replace(chosen, captions=final_set, lint=report, voice=voice, claims=claims),
            prior,
            warnings,
        )

    async def rank(self, state: CaptionState) -> CaptionUpdate:
        await self._stage(state, "rank")
        settled = state["settled"]
        prior = state["prior_audits"]
        if prior:
            fact_ids = _ledger_fact_ids(self.snapshot)
            if any(
                fact_id not in fact_ids
                for audit in prior
                for claim in records(audit["claims"])
                if (fact_id := claim.get("fact_id")) is not None
            ):
                return {"result": _invalid_request("Prior audit cites a fact outside the snapshot")}
        plan = state["plan"]
        allowed_facts = {
            str(angle["id"]): set(strings(angle["allowed_fact_ids"]))
            for angle in records(plan.brief["angles"])
        }
        audits = {str(a["candidate"]): a for a in settled.claims.audits}
        reconciled = []
        citation_mismatches: set[str] = set()
        for candidate in settled.captions.candidates:
            angle = candidate.angle_id
            if settled.claims.passed[angle]:
                claims = records(audits[angle]["claims"])
                uses = audited_caption_citations(candidate.caption, claims)
                candidate = replace(candidate, claims_used=uses)
                if any(use.fact_id not in allowed_facts[angle] for use in uses) or (
                    not _caption_uses_match(
                        candidate.caption, [asdict(use) for use in uses], claims
                    )
                ):
                    citation_mismatches.add(angle)
            reconciled.append(candidate)
        result = rank_and_pick(
            replace(settled.captions, candidates=tuple(reconciled)),
            settled.lint,
            [VoiceScore.from_dict(score) for score in settled.voice.scores],
            settled.claims.passed,
            citation_mismatches=citation_mismatches,
        )
        _, voice_warnings = best_effort([settled.voice])
        if any(not settled.voice.passed[item.angle_id] for item in result.ranked):
            voice_warnings.append("voice confidence: low")
        warnings = tuple(
            dict.fromkeys(
                (
                    *plan.warnings,
                    *settled.captions.warnings,
                    *voice_warnings,
                    *state["warnings"],
                    *result.warnings,
                )
            )
        )
        needs = tuple(dict.fromkeys((*plan.needs_input, *settled.captions.needs_input)))
        if result.status == "failed":
            return {
                "result": CaptionGraphOutcome(
                    "failed",
                    warnings=warnings,
                    needs_input=needs,
                    error_code="invalid_output",
                    error_message="Fewer than two valid captions: " + "; ".join(result.warnings),
                )
            }

        rank = [item.angle_id for item in result.ranked]
        scores = {str(s["candidate"]): s for s in settled.voice.scores}
        candidates = []
        for item in result.ranked:
            c = item.candidate
            assert_displayable(c, audits[item.angle_id])
            candidates.append(
                {
                    **asdict(c),
                    "hashtags": list(c.hashtags),
                    "claims_used": [asdict(claim) for claim in c.claims_used],
                    "assumptions": list(c.assumptions),
                }
            )
        output: dict[str, object] = {
            "intent": state["intent"].intent,
            "brief": plan.brief,
            "evidence_selection": state["evidence"].selection,
            "candidates": candidates,
            "scores": [scores[angle] for angle in rank],
            "audits": [dict(audits[angle]) for angle in rank],
            "rank": rank,
            "recommended": result.recommended,
        }
        if prior:
            output["prior_audits"] = prior
        return {
            "result": CaptionGraphOutcome(
                "ready", output, warnings, needs, receipts=caption_audit_receipts(output)
            )
        }


def _invalid_request(message: str) -> CaptionGraphOutcome:
    return CaptionGraphOutcome("failed", error_code="invalid_request", error_message=message)


def _after_intent(state: CaptionState) -> Literal["strategist", "__end__"]:
    return "__end__" if "result" in state else "strategist"


def _after_lint(state: CaptionState) -> Literal["copywriter", "critics"]:
    return "copywriter" if state.get("revision") else "critics"


def _after_critics(state: CaptionState) -> Literal["copywriter", "rank"]:
    return "copywriter" if state.get("revision") else "rank"


async def run_caption_graph(
    request: CaptionRequest, deps: CaptionGraphDeps, ctx: StageContext
) -> CaptionGraphOutcome:
    """Run one caption proposal graph; the operation runner owns timeouts and finalization."""
    if not request.brand_id or request.snapshot.get("brand_id") != request.brand_id:
        return _invalid_request("Snapshot brand does not match the request")
    if (request.button is None) == (request.request_text is None):
        return _invalid_request("Provide exactly one open request or button selection")
    if request.request_text is not None and not request.request_text.strip():
        return _invalid_request("Open caption request must not be blank")
    if request.button is None and request.prices:
        return _invalid_request("Only a structured brief can supply prices")
    if request.previous is not None:
        fact_ids = _ledger_fact_ids(request.snapshot)
        fields = mapping(request.snapshot.get("fields"))
        cta_ids = {row["id"] for row in records(fields.get("s4.ctas"))}
        for candidate in request.previous:
            if candidate.cta_id is not None and candidate.cta_id not in cta_ids:
                return _invalid_request("Previous caption CTA is outside the snapshot scope")
            if any(claim.fact_id not in fact_ids for claim in candidate.claims_used):
                return _invalid_request("Previous caption cites a fact outside the snapshot")

    findings = _find_injections(request)
    nodes = _CaptionGraph(request, deps, ctx)
    graph = StateGraph(CaptionState)
    graph.add_node("intent", nodes.intent)
    graph.add_node("strategist", nodes.strategist)
    graph.add_node("evidence", nodes.evidence)
    graph.add_node("copywriter", nodes.copywriter)
    graph.add_node("lint", nodes.lint)
    graph.add_node("critics", nodes.critics)
    graph.add_node("rank", nodes.rank)
    graph.add_edge(START, "intent")
    graph.add_conditional_edges("intent", _after_intent)
    graph.add_edge("strategist", "evidence")
    graph.add_edge("evidence", "copywriter")
    graph.add_edge("copywriter", "lint")
    graph.add_conditional_edges("lint", _after_lint)
    graph.add_conditional_edges("critics", _after_critics)
    graph.add_edge("rank", END)

    progress = RunProgress()
    try:
        final = await graph.compile().ainvoke({"progress": progress, "prices": request.prices})
        result: CaptionGraphOutcome = final["result"]
        if result.output is not None:
            _output_validator().validate(result.output)
    except (StructuredOutputError, ValidationError):
        result = CaptionGraphOutcome(
            "failed", error_code="invalid_output", error_message="Caption graph output is invalid"
        )
    envelope = apply_injection_findings({"warnings": list(result.warnings)}, findings)
    return replace(
        result,
        injection_suspected=envelope.get("injection_suspected") is True,
        warnings=tuple(strings(envelope["warnings"])),
        stages=tuple(progress.stages),
        budget={key: used for key, used in progress.counts.items()},
    )
