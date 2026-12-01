"""Paired first-draft experiment for #92, outside the caption operation."""

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import fmean
from time import monotonic
from typing import cast

import httpx

from content_gen.adapters.real.openai_compat import OpenAIChatModel, OpenAIEmbedder
from content_gen.agents.c0_intent import build_button_request, parse_intent
from content_gen.agents.c1_strategist import plan_post
from content_gen.agents.c2_evidence import C2Result, select_evidence
from content_gen.agents.c3_copywriter import write_captions
from content_gen.agents.c4_checks import BriefPrice, brief_prices
from content_gen.agents.c4_lint import LintContext, cosine, lint
from content_gen.agents.c5_voice import critique_voice
from content_gen.evals.compare import (
    Budget,
    Cell,
    ComparisonTransport,
    _BudgetedText,
    expand_cells,
    read_matrix,
)
from content_gen.evals.sets import EvalCase, load_set
from content_gen.operations.retry import RetryingModelPort
from content_gen.operations.snapshot import load_pinned_snapshot
from content_gen.ports.embedding import EmbeddingPort
from content_gen.ports.model import ChatMessage, ModelCall, ModelError, ModelPort, ModelResponse
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.registry import DEFAULT_LOCK_PATH, PromptRegistry
from content_gen.wiring import load_default_prompts

_CAPTIONS = "content.generate_captions"
_ARMS = ("one_call", "three_calls")
_EXPECTED_FAILURE = (ValueError, ModelError, TimeoutError)
_SYNTHETIC_SETS = frozenset({"claim_traps", "injection", "multi_brand", "non_english", "sparse"})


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


async def _prepare(case: EvalCase, baseline: _Models, prompts: PromptRegistry) -> _Prepared:
    payload = case.payload()
    snapshot = load_pinned_snapshot(payload)
    data = mapping(payload.get("input"))
    request = cast(str | None, data.get("user_request"))
    brief = mapping(data.get("brief"))
    if brief:
        intent = build_button_request(
            snapshot,
            platform=cast(str, brief["platform"]),
            pillar_id=cast(str, brief["pillar_id"]),
            campaign_id=cast(str | None, brief.get("campaign_id")),
            segment_id=cast(str | None, brief.get("segment_id")),
            objective_id=cast(str | None, brief.get("objective_id")),
            cta_id=cast(str | None, brief.get("cta_id")),
        ).intent
    else:
        parsed = await parse_intent(
            request or "", snapshot, model=baseline.port, prompts=prompts, models=baseline.registry
        )
        if parsed.status != "ready":
            raise ValueError("Caption intent did not resolve to ready")
        intent = parsed.intent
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
    evidence = await select_evidence(
        plan.brief,
        snapshot,
        platform=platform,
        model=baseline.port,
        prompts=prompts,
        models=baseline.registry,
    )
    return _Prepared(snapshot, plan.brief, evidence, platform, request, brief_prices(brief))


@dataclass
class _Meter:
    inner: ModelPort
    attempts: int = 0
    responses: list[ModelResponse] = field(default_factory=list)

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        self.attempts += 1
        response = await self.inner.chat(call, messages, json_schema)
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


@dataclass
class _Arm:
    metrics: _Metrics = field(default_factory=_Metrics)
    c3_attempts: int = 0
    c3_cached: int = 0
    pairwise_distances: tuple[float, ...] = ()
    voice_n: int = 0
    failure: str | None = None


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
        result.failure = f"C3/{type(exc).__name__}"
        return result
    finally:
        result.c3_attempts = meter.attempts
        result.c3_cached = sum(response.cached for response in meter.responses)
        usage = [response.usage for response in meter.responses]
        if meter.attempts and meter.attempts == len(usage):
            result.metrics.prompt_tokens = sum(row.prompt_tokens for row in usage)
            result.metrics.completion_tokens = sum(row.completion_tokens for row in usage)
            costs = [row.cost for row in usage]
            if all(cost is not None for cost in costs):
                result.metrics.c3_egp = sum(cost for cost in costs if cost is not None)
        if meter.attempts and not result.c3_cached:
            result.metrics.fresh_c3_ms = round((monotonic() - started) * 1000)
    snapshot = prepared.snapshot
    embedding = _MeasuredEmbeddings(embedder)
    try:
        checked = await lint(
            draft.captions,
            LintContext(
                fields=mapping(snapshot.get("fields")),
                platform=prepared.platform,
                cta_required=prepared.brief["cta_id"] is not None,
                recent_first_lines=[
                    str(row["first_line"]) for row in records(snapshot.get("recent_posts"))
                ],
                fact_ids=frozenset(draft.fact_aliases.values()),
                prices=prepared.prices,
            ),
            embedding,
        )
    except _EXPECTED_FAILURE as exc:
        result.failure = f"C4/{type(exc).__name__}"
        return result
    result.metrics.first_pass_lint = checked.passed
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
        result.failure = f"C5/{type(exc).__name__}"
        return result
    result.voice_n = len(voice.scores)
    result.metrics.voice = fmean(cast(int, row["overall"]) for row in voice.scores)
    return result


def _mean(values: Sequence[float]) -> dict[str, float | int | None]:
    return {"n": len(values), "mean": fmean(values) if values else None}


def _summarize(pairs: Sequence[tuple[_Arm, _Arm]]) -> dict[str, object]:
    metrics: dict[str, object] = {}
    for metric in fields(_Metrics):
        left, right, deltas = [], [], []
        for row_one, row_three in pairs:
            one = getattr(row_one.metrics, metric.name)
            three = getattr(row_three.metrics, metric.name)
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
        "pairs_complete": sum(not one.failure and not three.failure for one, three in pairs),
        "metrics": metrics,
    }


async def compare_copywriters(
    cases: Sequence[EvalCase],
    candidates: Mapping[str, _Models],
    baseline: _Models,
    prompts: PromptRegistry,
    embedder: EmbeddingPort,
) -> dict[str, object]:
    paired: dict[str, list[tuple[_Arm, _Arm]]] = {name: [] for name in candidates}
    rows: list[dict[str, object]] = []
    for index, case in enumerate(cases):
        try:
            prepared = await _prepare(case, baseline, prompts)
        except _EXPECTED_FAILURE as exc:
            rows.append({"case": case.id, "prep_failure": type(exc).__name__})
            continue
        for name, candidate in candidates.items():
            arms: dict[str, _Arm] = {}
            for arm_name in _ARMS if index % 2 == 0 else reversed(_ARMS):
                arms[arm_name] = await _arm(
                    prepared,
                    candidate,
                    baseline,
                    prompts,
                    embedder,
                    split=arm_name == "three_calls",
                )
            paired[name].append((arms["one_call"], arms["three_calls"]))
            rows.append({"case": case.id, "model": name, **{k: asdict(v) for k, v in arms.items()}})
    return {
        "cases_requested": len(cases),
        "prep_failures": sum("prep_failure" in row for row in rows),
        "results": {name: _summarize(pairs) for name, pairs in paired.items()},
        "cases": rows,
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
    keys = {endpoint.api_key_env for endpoint in registry.endpoints.values()}
    secrets = tuple(env[name] for name in keys if name is not None and env.get(name))
    async with httpx.AsyncClient(
        transport=ComparisonTransport(budget, cache_dir, secrets=secrets)
    ) as client:
        baseline = _Models(
            RetryingModelPort(
                _BudgetedText(OpenAIChatModel(registry, env=env, client=client), budget)
            ),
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
    runs_dir: Path,
) -> Path:
    if not approved_external_data and source not in _SYNTHETIC_SETS:
        raise ValueError("Select a named synthetic set or attest --approved-external-data")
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
    report = asyncio.run(_run_live(cases, cells, registry, env, budget, cache_dir))
    path = runs_dir / f"{started_at:%Y%m%dT%H%M%S%fZ}-copywriter-{eval_set.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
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
