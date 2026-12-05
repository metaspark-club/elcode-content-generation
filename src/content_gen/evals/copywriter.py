"""Paired first-draft experiment for #92, outside the caption operation."""

import asyncio
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import fmean
from time import monotonic
from typing import cast
from uuid import uuid4

import httpx

from content_gen.adapters.real.openai_compat import OpenAIChatModel, OpenAIEmbedder
from content_gen.agents.c0_intent import build_button_request, parse_intent
from content_gen.agents.c1_strategist import plan_post
from content_gen.agents.c2_evidence import C2Result, select_evidence
from content_gen.agents.c3_copywriter import FIRST_DRAFT_PROMPT_REF, write_captions
from content_gen.agents.c4_checks import BriefPrice, IssueCode, brief_prices
from content_gen.agents.c4_lint import LintContext, cosine, lint
from content_gen.agents.c5_voice import critique_voice
from content_gen.evals.compare import (
    Budget,
    BudgetExhaustedError,
    Cell,
    ComparisonTransport,
    _BudgetedText,
    expand_cells,
    read_matrix,
)
from content_gen.evals.runner import require_live_keys
from content_gen.evals.sets import (
    EvalCase,
    is_public_synthetic_set,
    is_seeded_or_synthetic,
    load_set,
    private_eval_destination,
)
from content_gen.operations.provenance import (
    InMemoryProvenanceSink,
    ProvenanceRecorder,
    RecordingModelPort,
)
from content_gen.operations.retry import RetryingModelPort
from content_gen.operations.snapshot import load_pinned_snapshot
from content_gen.ports.embedding import EmbeddingPort
from content_gen.ports.model import ChatMessage, ModelCall, ModelError, ModelPort, ModelResponse
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.registry import DEFAULT_LOCK_PATH, PromptRegistry
from content_gen.prompts.structured import StructuredOutputError
from content_gen.prompts.untrusted import contains_hidden_chars
from content_gen.wiring import load_default_prompts

_CAPTIONS = "content.generate_captions"
_ARMS = ("one_call", "three_calls")
_DEFAULT_RUNS = Path("evals/runs")
_EXPECTED_FAILURE = (ValueError, ModelError, TimeoutError)


@dataclass(frozen=True)
class _Prepared:
    snapshot: Mapping[str, object]
    brief: Mapping[str, object]
    evidence: C2Result
    platform: str
    request: str | None
    prices: tuple[BriefPrice, ...]


@dataclass(frozen=True)
class _Models:
    port: ModelPort
    registry: ModelRegistry


async def _checkpoint() -> None:
    pass


@dataclass(frozen=True)
class _RecordedModel:
    inner: ModelPort
    recorder: ProvenanceRecorder
    label: str

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        port = RecordingModelPort(
            self.inner, self.recorder, node=f"{self.label}:{call.agent}", checkpoint=_checkpoint
        )
        # Each send gets its own provenance scope, including concurrent angles.
        async with self.recorder.logical_call():
            return await port.chat(call, messages, json_schema)


async def _prepare(
    payload: Mapping[str, object], baseline: _Models, prompts: PromptRegistry
) -> _Prepared:
    snapshot = load_pinned_snapshot(payload)
    data = mapping(payload.get("input"))
    request = cast(str | None, data.get("user_request"))
    submitted = mapping(data.get("brief"))
    if bool(submitted) == (request is not None):
        raise ValueError("Provide exactly one open request or button selection")
    if contains_hidden_chars(data) or (request is not None and not request.strip()):
        raise ValueError("Caption request is blank or contains control characters")
    needs_input: Sequence[str] = ()
    if submitted:
        intent = build_button_request(
            snapshot,
            platform=cast(str, submitted["platform"]),
            pillar_id=cast(str, submitted["pillar_id"]),
            campaign_id=cast(str | None, submitted.get("campaign_id")),
            segment_id=cast(str | None, submitted.get("segment_id")),
            objective_id=cast(str | None, submitted.get("objective_id")),
            cta_id=cast(str | None, submitted.get("cta_id")),
        ).intent
    else:
        parsed = await parse_intent(
            request or "", snapshot, model=baseline.port, prompts=prompts, models=baseline.registry
        )
        if parsed.status != "ready":
            raise ValueError("Caption intent did not resolve to ready")
        intent = parsed.intent
        needs_input = parsed.needs_input
    platform = str(intent["platform"])
    retrieved = mapping(snapshot.get("retrieval_candidates"))
    plan = await plan_post(
        intent,
        snapshot,
        model=baseline.port,
        prompts=prompts,
        models=baseline.registry,
        selection_fact_ids=tuple(str(row["fact_id"]) for row in records(retrieved.get("facts"))),
    )
    brief = {**plan.brief, "needs_input": list(dict.fromkeys((*needs_input, *plan.needs_input)))}
    evidence = await select_evidence(
        brief,
        snapshot,
        platform=platform,
        model=baseline.port,
        prompts=prompts,
        models=baseline.registry,
    )
    return _Prepared(snapshot, brief, evidence, platform, request, brief_prices(submitted))


@dataclass
class _Meter:
    inner: ModelPort
    attempts: int = 0
    denied: int = 0
    responses: list[ModelResponse] = field(default_factory=list)

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        self.attempts += 1
        try:
            response = await self.inner.chat(call, messages, json_schema)
        except BudgetExhaustedError:
            self.attempts -= 1
            self.denied += 1
            raise
        self.responses.append(response)
        return response


@dataclass
class _MeasuredEmbeddings:
    inner: EmbeddingPort
    vectors: list[tuple[float, ...]] = field(default_factory=list)

    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        self.vectors = await self.inner.embed(texts)
        return self.vectors


@dataclass
class _Metrics:
    first_pass_lint: bool | None = None
    diversity: float | None = None
    voice: float | None = None
    fresh_c3_ms: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    c3_egp: float | None = None


@dataclass(frozen=True)
class _DraftIssues:
    angle: str
    hard: list[IssueCode]
    soft: list[IssueCode]


@dataclass
class _Arm:
    metrics: _Metrics = field(default_factory=_Metrics)
    c3_attempts: int = 0
    c3_cached: int = 0
    pairwise_distances: tuple[float, ...] = ()
    voice_n: int = 0
    failure: str | None = None
    failure_detail: list[str] = field(default_factory=list)
    first_pass_issues: list[_DraftIssues] = field(default_factory=list)

    def set_failure(self, stage: str, exc: Exception) -> None:
        self.failure = f"{stage}/{type(exc).__name__}"
        if isinstance(exc, StructuredOutputError):
            self.failure_detail = list(exc.failure_detail)


async def _arm(
    prepared: _Prepared,
    candidate: _Models,
    baseline: _Models,
    prompts: PromptRegistry,
    embedder: EmbeddingPort,
    *,
    split: bool,
) -> _Arm:
    result = _Arm()
    meter = _Meter(candidate.port)
    started = monotonic()
    try:
        draft = await write_captions(
            prepared.brief,
            prepared.evidence,
            prepared.snapshot,
            platform=prepared.platform,
            model=RetryingModelPort(meter),
            prompts=prompts,
            models=candidate.registry,
            user_request=prepared.request,
            prices=prepared.prices,
            independent_angles=split,
        )
    except _EXPECTED_FAILURE as exc:
        result.set_failure("C3", exc)
        return result
    finally:
        result.c3_attempts = meter.attempts
        result.c3_cached = sum(response.cached for response in meter.responses)
        usage = [response.usage for response in meter.responses]
        if not meter.denied and meter.attempts and meter.attempts == len(usage):
            if all(row.prompt_tokens_reported for row in usage):
                result.metrics.prompt_tokens = sum(row.prompt_tokens for row in usage)
            if all(row.completion_tokens_reported for row in usage):
                result.metrics.completion_tokens = sum(row.completion_tokens for row in usage)
            costs = [row.cost for row in usage]
            if all(cost is not None for cost in costs):
                result.metrics.c3_egp = sum(cost for cost in costs if cost is not None)
            if not result.c3_cached:
                result.metrics.fresh_c3_ms = round((monotonic() - started) * 1000)
    snapshot = prepared.snapshot
    embedding = _MeasuredEmbeddings(embedder)
    try:
        checked = await lint(
            draft.captions,
            LintContext.from_snapshot(
                snapshot,
                platform=prepared.platform,
                cta_required=prepared.brief["cta_id"] is not None,
                fact_ids=frozenset(draft.fact_aliases.values()),
                prices=prepared.prices,
            ),
            embedding,
        )
    except _EXPECTED_FAILURE as exc:
        result.set_failure("C4", exc)
        return result
    result.metrics.first_pass_lint = checked.passed
    result.first_pass_issues = [
        _DraftIssues(
            row.angle_id,
            [issue.code for issue in row.hard],
            [issue.code for issue in row.soft],
        )
        for row in checked.results
    ]
    result.pairwise_distances = tuple(
        1 - min(1.0, max(-1.0, cosine(left, right)))
        for left, right in combinations(embedding.vectors, 2)
    )
    result.metrics.diversity = fmean(result.pairwise_distances)
    captions = replace(draft.captions, candidates=tuple(row.fixed for row in checked.results))
    try:
        voice = await critique_voice(
            captions,
            prepared.brief,
            snapshot,
            platform=prepared.platform,
            model=baseline.port,
            prompts=prompts,
            models=baseline.registry,
        )
    except _EXPECTED_FAILURE as exc:
        result.set_failure("C5", exc)
        return result
    result.voice_n = len(voice.scores)
    result.metrics.voice = fmean(cast(int, row["overall"]) for row in voice.scores)
    return result


def _mean(values: Sequence[float]) -> dict[str, float | int | None]:
    return {"n": len(values), "mean": fmean(values) if values else None}


def _output_caps(registry: ModelRegistry, prompts: PromptRegistry) -> dict[str, dict[str, int]]:
    caps = {}
    for arm, ref, sends in (
        ("one_call", FIRST_DRAFT_PROMPT_REF, 1),
        ("three_calls", "caption.copywriter.angle@1.0.0", 3),
    ):
        call = registry.resolve_call(prompts.resolve(ref))
        cap = call.max_tokens + registry.endpoint(call.model_alias).max_tokens_headroom
        caps[arm] = {
            "initial_requests": sends,
            "max_tokens_per_send": cap,
            "max_tokens_total": cap * sends,
        }
    return caps


def _summarize(pairs: Sequence[dict[str, _Arm]]) -> dict[str, object]:
    metrics: dict[str, object] = {}
    for metric in fields(_Metrics):
        left, right, deltas = [], [], []
        for pair in pairs:
            row_one, row_three = (pair.get(arm) for arm in _ARMS)
            one = getattr(row_one.metrics, metric.name) if row_one is not None else None
            three = getattr(row_three.metrics, metric.name) if row_three is not None else None
            if one is not None:
                left.append(float(one))
            if three is not None:
                right.append(float(three))
            if one is not None and three is not None:
                deltas.append(float(three) - float(one))
        metrics[metric.name] = dict(
            zip((*_ARMS, "three_minus_one"), map(_mean, (left, right, deltas)), strict=True)
        )
    return {
        "pairs_attempted": len(pairs),
        "pairs_with_both_arms": sum(len(pair) == 2 for pair in pairs),
        "pairs_complete": sum(
            len(pair) == 2 and all(arm.failure is None for arm in pair.values()) for pair in pairs
        ),
        "metrics": metrics,
        "first_pass_issue_counts": {
            arm: dict(
                Counter(
                    code
                    for pair in pairs
                    if arm in pair
                    for draft in pair[arm].first_pass_issues
                    for code in draft.hard
                )
            )
            for arm in _ARMS
        },
    }


async def compare_copywriters(
    cases: Sequence[EvalCase],
    candidates: Mapping[str, _Models],
    baseline: _Models,
    prompts: PromptRegistry,
    embedder: EmbeddingPort,
    *,
    budget: Budget | None = None,
) -> dict[str, object]:
    paired: dict[str, list[dict[str, _Arm]]] = {name: [] for name in candidates}
    rows: list[dict[str, object]] = []
    traces: dict[str, InMemoryProvenanceSink] = {}
    interrupted: dict[str, object] | None = None
    cases_started = 0

    def stop(case: EvalCase, *, started: bool, **details: str) -> bool:
        nonlocal interrupted
        if budget is None or budget.reason is None or (started and not budget.denied):
            return False
        interrupted = {"case": case.id, "started": started, "reason": budget.reason, **details}
        return True

    for index, case in enumerate(cases):
        if stop(case, started=False, stage="prepare"):
            break
        cases_started += 1
        operation_id = str(uuid4())
        payload = case.payload()
        sink = InMemoryProvenanceSink()
        traces[operation_id] = sink
        recorder = ProvenanceRecorder(operation_id, payload, sink)
        prepared_models = _Models(
            RetryingModelPort(_RecordedModel(baseline.port, recorder, "prepare")), baseline.registry
        )
        try:
            prepared = await _prepare(payload, prepared_models, prompts)
        except _EXPECTED_FAILURE as exc:
            if stop(case, started=True, stage="prepare"):
                break
            row: dict[str, object] = {
                "case": case.id,
                "trace_id": operation_id,
                "prep_failure": type(exc).__name__,
            }
            if isinstance(exc, StructuredOutputError):
                row["failure_detail"] = list(exc.failure_detail)
            rows.append(row)
            continue
        for name, candidate in candidates.items():
            arms: dict[str, _Arm] = {}
            for arm_name in _ARMS if index % 2 == 0 else reversed(_ARMS):
                details = {"stage": "arm", "model": name, "arm": arm_name}
                if stop(case, started=False, **details):
                    break
                arms[arm_name] = await _arm(
                    prepared,
                    _Models(_RecordedModel(candidate.port, recorder, arm_name), candidate.registry),
                    _Models(
                        RetryingModelPort(_RecordedModel(baseline.port, recorder, arm_name)),
                        baseline.registry,
                    ),
                    prompts,
                    embedder,
                    split=arm_name == "three_calls",
                )
                if stop(case, started=True, **details):
                    if not arms[arm_name].c3_attempts:
                        del arms[arm_name]
                    break
            if arms:
                paired[name].append(arms)
                rows.append(
                    {
                        "case": case.id,
                        "model": name,
                        "trace_id": operation_id,
                        **{k: asdict(v) for k, v in arms.items()},
                    }
                )
            if interrupted is not None:
                break
        if interrupted is not None:
            break
    return {
        "cases_requested": len(cases),
        "cases_started": cases_started,
        "prep_failures": sum("prep_failure" in row for row in rows),
        "interrupted": interrupted,
        "results": {
            name: {
                "initial_output_caps": _output_caps(candidates[name].registry, prompts),
                **_summarize(pairs),
            }
            for name, pairs in paired.items()
        },
        "cases": rows,
        "call_records": {
            trace_id: [
                {
                    "agent": row.agent,
                    "node": row.node,
                    "prompt_ref": row.prompt_ref,
                    "output_schema": row.output_schema,
                    "model": row.model_name,
                    "provider": row.params.get("provider"),
                    "latency_ms": row.latency_ms,
                    "input_tokens": row.input_tokens,
                    "output_tokens": row.output_tokens,
                    "cost_egp": row.params.get("cost"),
                    "cached": row.params.get("cached", False),
                    "status": row.status,
                    "error_code": row.error_code,
                }
                for row in sink.records.get(trace_id, ())
            ]
            for trace_id, sink in traces.items()
        },
    }


async def _run_live(
    cases: Sequence[EvalCase],
    cells: Sequence[Cell],
    registry: ModelRegistry,
    env: Mapping[str, str],
    budget: Budget,
    cache_dir: Path | None,
) -> dict[str, object]:
    bge = registry.endpoint("embedding-main")
    if bge.model_name.split("/")[-1].lower() != "bge-m3":
        raise ValueError("The comparison requires BGE-M3 embeddings")
    require_live_keys(registry, env)
    keys = {endpoint.api_key_env for endpoint in registry.endpoints.values()}
    secrets = tuple(env[name] for name in keys if name is not None and env.get(name))
    async with httpx.AsyncClient(
        transport=ComparisonTransport(budget, cache_dir, secrets=secrets)
    ) as client:
        baseline = _Models(
            _BudgetedText(OpenAIChatModel(registry, env=env, client=client), budget),
            registry,
        )
        candidates = {
            cell.candidate: _Models(
                _BudgetedText(OpenAIChatModel(cell.registry, env=env, client=client), budget),
                cell.registry,
            )
            for cell in cells
        }
        return await compare_copywriters(
            cases,
            candidates,
            baseline,
            load_default_prompts(),
            OpenAIEmbedder(bge, env=env, client=client),
            budget=budget,
        )


def run_copywriter(
    source: str,
    *,
    case_ids: Sequence[str],
    model_names: Sequence[str],
    matrix_path: Path,
    env: Mapping[str, str],
    budget: Budget,
    cache_dir: Path | None,
    approved_external_data: bool,
    started_at: datetime,
    runs_dir: Path | None,
) -> Path:
    public_synthetic = is_public_synthetic_set(source)
    if not public_synthetic:
        if not approved_external_data:
            raise ValueError("Select a named synthetic set or attest --approved-external-data")
        runs_dir = private_eval_destination(runs_dir)
        cache_dir = None
    if not 1 <= len(model_names) <= 3 or len(set(model_names)) != len(model_names):
        raise ValueError("Select one to three distinct copywriter candidates")
    eval_set = load_set(source)
    cases = [
        case
        for case in eval_set.cases
        if case.operation_type == _CAPTIONS and (not case_ids or case.id in case_ids)
    ]
    if not cases or set(case_ids) - {case.id for case in cases}:
        raise ValueError("Select existing generate_captions cases")
    if (
        not public_synthetic
        and any("golden" in case.tags for case in cases)
        and any(is_seeded_or_synthetic(case) for case in cases)
    ):
        raise ValueError("Select golden or seeded/synthetic copywriter cases separately")
    inputs = (mapping(case.payload().get("input")) for case in cases)
    if any(data.get("previous_candidates") or data.get("revision_instructions") for data in inputs):
        raise ValueError("The copywriter experiment only evaluates first drafts")
    matrix, matrix_hash = read_matrix(matrix_path)
    role = next((role for role in matrix.roles if role.agents == ["C3"]), None)
    if role is None:
        raise ValueError("Matrix needs a copywriter-only role")
    options = {item if isinstance(item, str) else item.model: item for item in role.candidates}
    if set(model_names) - options.keys():
        raise ValueError("Select copywriter models from the comparison matrix")
    role = role.model_copy(update={"candidates": [options[name] for name in model_names]})
    baseline_path = Path(matrix.baseline)
    registry = ModelRegistry.from_toml(baseline_path)
    cells = expand_cells(matrix.model_copy(update={"roles": [role]}), registry)
    path = (
        runs_dir or _DEFAULT_RUNS
    ) / f"{started_at:%Y%m%dT%H%M%S%fZ}-copywriter-{eval_set.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = asyncio.run(_run_live(cases, cells, registry, env, budget, cache_dir))
    path.write_text(
        json.dumps(
            {
                "started_at": started_at.isoformat(),
                "set": eval_set.name,
                "matrix_sha256": matrix_hash,
                "baseline_sha256": sha256(baseline_path.read_bytes()).hexdigest(),
                "prompt_lock_sha256": sha256(DEFAULT_LOCK_PATH.read_bytes()).hexdigest(),
                "budget": {**asdict(budget.snapshot()), "stop_reason": budget.reason},
                **report,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path
