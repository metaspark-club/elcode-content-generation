"""Offline comparison scenarios for #162 and the #161 evaluation decision."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from content_gen.evals.compare import (
    Budget,
    BudgetExhaustedError,
    Cell,
    CellResult,
    ComparisonTransport,
    Matrix,
    compare_cells,
    expand_cells,
)
from content_gen.evals.report import render_comparison, write_comparison
from content_gen.evals.runner import CaseRun
from content_gen.evals.scorers import ScoreRow
from content_gen.evals.sets import ROOT
from content_gen.operations.provenance import LlmCallRecord
from content_gen.ports.registry import ModelRegistry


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
    "scenario",
    [
        "matrix-expands",
        "metrics-aggregate",
        "cheapest-passing-wins",
        "none-qualifies",
        "budget-requests-stop",
        "budget-cost-stop",
        "cache-hit-free",
        "unknown-cost",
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
    if scenario == "cache-hit-free":

        async def send(request: httpx.Request) -> httpx.Response:
            assert request.headers["Authorization"] == "Bearer offline-test-key"
            return httpx.Response(
                200, json={"usage": {"cost": 0.5}, "choices": [{"message": {"content": "answer"}}]}
            )

        body: dict[str, object] = {"model": "small", "messages": [{"role": "user", "content": "x"}]}
        for cache_dir, expected in ((tmp_path, [0.5, 0.0]), (None, [0.5, 0.5])):
            cache_budget = Budget(max_requests=2, max_cost=1)
            transport = ComparisonTransport(
                cache_budget,
                cache_dir,
                secrets=("offline-test-key",),
                inner=httpx.MockTransport(send),
            )

            async def exercise(transport: ComparisonTransport) -> list[float]:
                async with httpx.AsyncClient(
                    transport=transport, headers={"Authorization": "Bearer offline-test-key"}
                ) as client:
                    observed: list[float] = []
                    for item in (body, dict(reversed(body.items()))):
                        response = await client.post(
                            "https://provider.test/v1/chat/completions", json=item
                        )
                        observed.append(response.json()["usage"]["cost"])
                    return observed

            assert asyncio.run(exercise(transport)) == expected
            assert cache_budget.cached_requests == int(cache_dir is not None)
            assert cache_budget.requests == (1 if cache_dir is not None else 2)
        assert all(b"offline-test-key" not in path.read_bytes() for path in tmp_path.iterdir())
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
            return scored(record, passed=cell.candidate == "small")
        if scenario == "cheapest-passing-wins" and cell.role_name == "vision":
            return scored(replace(call(agent), latency_ms=3 if cell.candidate == "strong" else 10))
        if scenario == "unknown-cost" and cell.candidate == "small":
            return scored(call(agent, cost=None))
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
    elif scenario == "cheapest-passing-wins":
        assert copy.recommendation == "small"
        assert result.roles[1].recommendation == "strong"
    elif scenario == "none-qualifies":
        assert copy.recommendation is None
        assert copy.top_scorer is not None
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
