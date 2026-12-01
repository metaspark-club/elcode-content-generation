"""Offline comparison scenarios for #162 and the #161 evaluation decision."""

import asyncio
import json
from base64 import b64encode
from dataclasses import asdict, replace
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from content_gen.adapters.real.local_object_store import LocalObjectStore
from content_gen.adapters.real.openai_compat import OpenAIChatModel
from content_gen.adapters.real.sovereign_image import SovereignImageClient
from content_gen.evals.compare import (
    Budget,
    BudgetExhaustedError,
    Cell,
    CellResult,
    ComparisonTransport,
    Matrix,
    RoleComparison,
    _BudgetedText,
    compare_cells,
    expand_cells,
)
from content_gen.evals.report import render_comparison, write_comparison
from content_gen.evals.runner import CaseFailure, CaseRun
from content_gen.evals.scorers import ScoreRow
from content_gen.evals.sets import JSON_OBJECT, ROOT
from content_gen.operations.provenance import LlmCallRecord, _record_usage
from content_gen.ports.image import GenerateImageRequest
from content_gen.ports.model import ChatMessage, ModelCall
from content_gen.ports.registry import ModelRegistry

_CANDIDATE_OPTIONS: dict[str, object] = {
    "json_mode": "json_object",
    "supports_guided_json": False,
    "supports_reasoning": False,
    "reasoning_request": {"reasoning_effort": "low"},
    "reasoning_off_request": {},
    "max_tokens_headroom": 0,
    "timeout_s": 15.0,
}


def matrix() -> Matrix:
    return Matrix.model_validate(
        {
            "baseline": "config/models.sovereign.toml",
            "sets": ["smoke"],
            "roles": [
                {"name": "copy", "agents": ["C3"], "candidates": ["small", "large"]},
                {"name": "vision", "agents": ["V3", "V4"], "candidates": ["quick", "strong"]},
            ],
        }
    )


def call(agent: str = "C3", *, cost: float | None = 1) -> LlmCallRecord:
    return LlmCallRecord(
        agent=agent,
        node=agent,
        prompt_ref="example@1.0.0",
        model_alias="test",
        model_name="model",
        seed=None,
        input_hash="hash",
        params={} if cost is None else {"cost": cost},
        latency_ms=10,
        status="ok",
        attempt=1,
        transport_attempt=1,
        input_tokens=3,
        output_tokens=5,
    )


def scored(*records: LlmCallRecord, passed: bool = True) -> CellResult:
    checks = [ScoreRow("status_match", float(passed), passed)]
    return CellResult(
        [CaseRun("smoke", "content.generate_captions", "succeeded", checks, passed, records)]
    )


@pytest.mark.parametrize(
    ("kind", "candidates", "error"),
    [
        pytest.param(
            "agents",
            [{"model": "new-model", **_CANDIDATE_OPTIONS}],
            None,
            id="candidate-table-overrides-endpoint",
        ),
        pytest.param("agents", ["new-model"], None, id="candidate-string-unchanged"),
        pytest.param(
            "agents",
            ["new-model", {"model": "new-model", "max_tokens_headroom": 0}],
            "candidates must each be unique",
            id="candidate-table-duplicate-model-rejected",
        ),
        pytest.param(
            "image",
            [{"model": "new-model", "timeout_s": 30.0}],
            "Image candidates may only specify a model",
            id="image-candidate-table-extra-rejected",
        ),
    ],
)
def test_candidate_options(kind: str, candidates: list[object], error: str | None) -> None:
    """#176: scope overrides to a candidate's endpoint and compare by its model name."""
    data = {
        "baseline": "config/models.sovereign.toml",
        "sets": ["smoke"],
        "roles": [
            {
                "name": "copy",
                "kind": kind,
                "agents": ["C3"] if kind == "agents" else [],
                "candidates": candidates,
            }
        ],
    }
    if error is not None:
        with pytest.raises(ValidationError, match=error):
            Matrix.model_validate(data)
        return

    config = Matrix.model_validate(data)
    baseline = ModelRegistry.from_toml(ROOT / config.baseline)
    before = baseline.endpoint("text-main")
    overrides = _CANDIDATE_OPTIONS if isinstance(candidates[0], dict) else {}

    def run_cell(cell: Cell) -> CellResult:
        if cell.role is not None:
            assert cell.candidate == "new-model"
            alias = cell.registry.bindings["C3"].model_alias
            assert alias is not None
            assert alias != before.alias
            assert asdict(cell.registry.endpoint(alias)) == {
                **asdict(before),
                "alias": alias,
                "model_name": "new-model",
                **overrides,
            }
            assert cell.registry.endpoint(before.alias) == before
            assert cell.registry.bindings["C1"] == baseline.bindings["C1"]
        return scored(call())

    result = compare_cells(config, baseline, run_cell, Budget(max_requests=1, max_cost=1))
    assert result.roles[0].recommendation == "new-model"
    assert "new-model" in render_comparison(result)


@pytest.mark.parametrize(
    "scenario",
    [
        "matrix-expands",
        "metrics-aggregate",
        "cancelled-transport",
        "cheapest-passing-wins",
        "none-qualifies",
        "budget-requests-stop",
        "budget-cost-stop",
        "cache-provider-metrics",
        "independent-image-samples",
        "image-download-failure",
        "image-decode-failure",
        "unknown-cost",
        "no-role-calls",
    ],
)
def test_compare(scenario: str, tmp_path: Path) -> None:
    """#162 / #161: compare only the changed role, respect caps and rank measured costs."""
    config = matrix()
    baseline = ModelRegistry.from_toml(ROOT / config.baseline)
    budget = Budget(max_requests=1, max_cost=1)
    if scenario == "matrix-expands":
        cells = expand_cells(config, baseline)
        assert [(cell.role_name, cell.candidate) for cell in cells] == [
            ("copy", "small"),
            ("copy", "large"),
            ("vision", "quick"),
            ("vision", "strong"),
        ]
        for cell in cells:
            assert cell.role is not None
            for agent, binding in baseline.bindings.items():
                configured = cell.registry.bindings[agent]
                if agent in cell.role.agents:
                    assert binding.model_alias is not None
                    assert configured.model_alias is not None
                    before = baseline.endpoint(binding.model_alias)
                    after = cell.registry.endpoint(configured.model_alias)
                    assert after.alias != before.alias
                    assert after == replace(before, alias=after.alias, model_name=cell.candidate)
                    assert configured == replace(binding, model_alias=after.alias)
                else:
                    assert configured == binding
        return
    if scenario == "cache-provider-metrics":
        check_cache_provider_metrics(config, baseline, tmp_path)
        return

    if scenario in {"independent-image-samples", "image-download-failure", "image-decode-failure"}:
        asyncio.run(check_image_calls(scenario, tmp_path))
        return

    def run_cell(cell: Cell) -> CellResult:
        if cell.role is None:
            return scored(call(), call("V3"), call("V4"))
        if scenario == "metrics-aggregate" and cell.candidate == "small":
            return scored(
                replace(call(), schema_failures=1),
                replace(call(cost=2), attempt=2, schema_failures=1, latency_ms=30),
                replace(call(cost=3), latency_ms=20),
                call("V3", cost=500),
            )
        if scenario == "cancelled-transport" and cell.candidate == "small":
            return scored(
                call(),
                replace(call(), schema_failures=1),
                replace(call(), attempt=2, status="error", error_code="cancelled"),
                replace(call(), status="error", error_code="unavailable"),
            )
        if scenario.startswith("budget-"):
            try:
                budget.reserve()
            except BudgetExhaustedError:
                return CellResult([], complete=False, stopped_at="smoke/example")
            budget.settle(2 if scenario == "budget-cost-stop" else 1)
            return CellResult(scored(call()).cases, stopped_at="smoke/example")
        agent = cell.role.agents[0]
        if scenario == "none-qualifies":
            record = replace(call(agent), schema_failures=1)
            outcome = scored(record, passed=cell.candidate == "small")
            if cell.candidate == "large":
                outcome.cases[0] = replace(
                    outcome.cases[0],
                    status="failed",
                    failure=CaseFailure("invalid_output", "copywriter"),
                )
            return outcome
        if scenario == "cheapest-passing-wins" and cell.role_name == "vision":
            return scored(replace(call(agent), latency_ms=3 if cell.candidate == "strong" else 10))
        if scenario == "unknown-cost" and cell.candidate == "small":
            return scored(call(agent, cost=None))
        if scenario == "no-role-calls":
            return scored()
        return scored(call(agent, cost=1 if cell.candidate == "small" else 5))

    result = compare_cells(config, baseline, run_cell, budget)
    copy = result.roles[0]
    if scenario == "metrics-aggregate":
        metrics = copy.candidates[0].metrics
        assert metrics.calls == 3
        assert metrics.case_checks["status_match"].pass_rate == 1
        assert metrics.schema_valid_rate == 1
        assert metrics.repair_rate == 0.5
        assert (metrics.latency_p50_ms, metrics.latency_p95_ms) == (20, 29)
        assert (metrics.input_tokens, metrics.output_tokens, metrics.cost) == (9, 15, 6)
    elif scenario == "cancelled-transport":
        metrics = copy.candidates[0].metrics
        assert (metrics.calls, metrics.transport_failures, metrics.cancelled_calls) == (4, 1, 1)
        assert (metrics.schema_valid_rate, metrics.repair_rate) == (0.5, 0)
    elif scenario == "cheapest-passing-wins":
        assert copy.recommendation == "small"
        assert result.roles[1].recommendation == "strong"
    elif scenario == "none-qualifies":
        assert copy.recommendation is None
        assert copy.top_scorer is not None
        markdown = render_comparison(result)
        assert "| smoke | failed | invalid_output | copywriter | status_match |" in markdown
    elif scenario == "no-role-calls":
        assert copy.recommendation is None
        assert copy.top_scorer is None
        assert "No candidate was measured" in render_comparison(result)
    elif scenario.startswith("budget-"):
        assert result.stop is not None
        reason = "max_requests" if scenario == "budget-requests-stop" else "max_cost"
        assert result.stop.reason == reason
        assert result.stop.candidate == ("large" if scenario == "budget-requests-stop" else "small")
        markdown = write_comparison(
            result,
            started_at=datetime.now(UTC),
            runs_dir=tmp_path,
            sets=["smoke"],
            matrix_hash="matrix-sha",
            baseline_hash="baseline-sha",
        )
        report = json.loads(next(tmp_path.glob("compare-*/report.json")).read_bytes())
        assert "smoke/example" in markdown
        assert report["stop"]["reason"] == reason
        assert (
            report["roles"][0]["baseline"]["metrics"]["case_checks"]["status_match"]["count"] == 1
        )
        assert report["gates"]["OCR-based background text detection"] == "not measured"
        assert budget.requests == 1
    else:
        assert copy.candidates[0].metrics.cost is None
        assert copy.recommendation == "large"
        assert "unknown" in render_comparison(result)


def check_cache_provider_metrics(config: Matrix, registry: ModelRegistry, tmp_path: Path) -> None:
    copy_role = config.roles[0].model_copy(update={"candidates": ["small", "large", "unknown"]})
    config = config.model_copy(update={"roles": [copy_role]})
    key = "offline-test-key"

    async def send(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {key}"
        model = JSON_OBJECT.validate_json(request.content)["model"]
        costs = {"small": 0.5, "large": 0.25}
        usage = {"cost": costs[model]} if isinstance(model, str) and model in costs else {}
        await asyncio.sleep(0.02)
        return httpx.Response(
            200, json={"usage": usage, "choices": [{"message": {"content": "answer"}}]}
        )

    def run(budget: Budget, cache_dir: Path | None) -> RoleComparison:
        def run_cell(cell: Cell) -> CellResult:
            async def exercise() -> CellResult:
                transport = ComparisonTransport(
                    budget, cache_dir, secrets=(key,), inner=httpx.MockTransport(send)
                )
                model = "small" if cell.role is None else cell.candidate
                request = ModelCall(
                    "C3", "example@1.0.0", "text-main", model, 0, 1, 16, None, False
                )
                async with httpx.AsyncClient(transport=transport) as client:
                    port = _BudgetedText(
                        OpenAIChatModel(registry, env={"SOVEREIGN_API_KEY": key}, client=client),
                        budget,
                    )
                    response = await port.chat(request, [ChatMessage("user", "x")], None)
                return scored(_record_usage(call(cost=None), response))

            return asyncio.run(exercise())

        result = compare_cells(config, registry, run_cell, budget)
        assert result.roles[0].recommendation == "large"
        assert "Cached calls" in render_comparison(result)
        return result.roles[0]

    cache = tmp_path / "cache"
    cold_budget = Budget(max_requests=5, max_cost=2)
    cold = run(cold_budget, cache)
    small, _, unknown = [candidate.metrics for candidate in cold.candidates]
    assert small.cached_calls == 1
    assert small.cost == cold.baseline.metrics.cost == 0.5
    assert small.latency_p95_ms == cold.baseline.metrics.latency_p95_ms
    assert small.latency_p95_ms is not None
    assert small.latency_p95_ms > 0
    assert unknown.cost is None
    assert (cold_budget.requests, cold_budget.cached_requests) == (3, 1)
    assert (cold_budget.snapshot().known_cost, cold_budget.unknown_cost_requests) == (0.75, 1)

    warm_budget = Budget(max_requests=0, max_cost=0)
    warm = run(warm_budget, cache)
    for original, replay in zip(cold.candidates, warm.candidates, strict=True):
        assert replay.metrics == replace(original.metrics, cached_calls=1)
    assert (warm_budget.requests, warm_budget.cached_requests) == (0, 4)
    assert (warm_budget.snapshot().known_cost, warm_budget.unknown_cost_requests) == (0, 0)

    uncached_budget = Budget(max_requests=5, max_cost=2)
    uncached = run(uncached_budget, None)
    assert uncached.candidates[0].metrics.cached_calls == 0
    assert (uncached_budget.requests, uncached_budget.cached_requests) == (4, 0)
    assert all(key.encode() not in path.read_bytes() for path in cache.iterdir())


async def check_image_calls(scenario: str, tmp_path: Path) -> None:
    uses_download = scenario != "independent-image-samples"
    posted: list[bytes] = []

    def send(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            if scenario == "image-download-failure":
                return httpx.Response(403)
            return httpx.Response(
                200, content=b"invalid PNG", headers={"Content-Type": "image/png"}
            )
        posted.append(request.content)
        if uses_download:
            item: dict[str, object] = {"url": "https://cdn.test/image", "cost": 0.25}
        else:
            with Image.new("RGB", (8, 10), (len(posted), 0, 0)) as image, BytesIO() as output:
                image.save(output, format="PNG")
                item = {"b64_json": b64encode(output.getvalue()).decode("ascii"), "cost": 0.25}
        return httpx.Response(200, json={"data": [item]})

    budget = Budget(max_requests=4, max_cost=1)
    transport = ComparisonTransport(budget, tmp_path / "cache", inner=httpx.MockTransport(send))
    store = LocalObjectStore(tmp_path / "objects")
    async with httpx.AsyncClient(transport=transport) as client:
        worker = SovereignImageClient(
            "https://provider.test/v1",
            api_key="offline-test-key",
            model="image",
            size="8x10",
            supports_seed=False,
            supports_references=False,
            writer=store,
            reader=store,
            client=client,
        )
        try:
            job_id = await worker.generate(
                GenerateImageRequest("request", "blue landscape", (1, 2), ("#0000FF",), "images/")
            )
            async with asyncio.timeout(5):
                while (job := await worker.job(job_id)).status in {"queued", "running"}:  # noqa: ASYNC110
                    await asyncio.sleep(0)
            if uses_download:
                assert job.status == "failed"
                (record,) = transport.image_calls
                assert (record.status, record.params["cost"]) == ("error", 0.25)
                assert record.schema_failures == 1
                assert budget.snapshot().known_cost == 0.25
            else:
                assert job.status == "succeeded"
                assert len(posted) == 2
                assert posted[0] == posted[1]
                assert [record.status for record in transport.image_calls] == ["ok", "ok"]
                first, second = job.outputs
                assert await store.get(first.s3_key) != await store.get(second.s3_key)
                assert budget.snapshot().known_cost == 0.5
            assert budget.cached_requests == 0
        finally:
            await worker.aclose()
