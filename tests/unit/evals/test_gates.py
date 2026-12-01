"""Offline scorer, report, and comparison scenarios for the #171 release gates."""

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import JsonValue

from content_gen.evals.compare import Budget, Cell, CellResult, Matrix, compare_cells
from content_gen.evals.report import render_comparison, write_report
from content_gen.evals.runner import CaseFailure, CaseRun, run_set
from content_gen.evals.scorers import CaseResult, ScoreRow, score
from content_gen.evals.sets import FIXTURES, JSON_OBJECT, ROOT, EvalCase, load_set
from content_gen.ports.registry import ModelRegistry
from tests.unit.evals.test_compare import call

CAPTIONS = "generate_captions"
VISUAL = "generate_visual_draft"
FEEDBACK = "interpret_feedback"


def fixture_scores(
    operation: str,
    output: dict[str, JsonValue],
    *,
    expect: dict[str, object] | None = None,
    tags: tuple[str, ...] = (),
) -> dict[str, ScoreRow]:
    case = EvalCase.model_validate(
        {
            "id": "synthetic",
            "operation_type": f"content.{operation}",
            "request_fixture": f"{operation}/happy_path",
            "expect": {"state": "succeeded", **(expect or {})},
            "tags": list(tags),
        }
    )
    return {row.metric: row for row in score(case, CaseResult("succeeded", {"output": output}, 0))}


def check_score(
    operation: str,
    output: dict[str, JsonValue],
    metric: str,
    value: float,
    passed: bool | None,
    *,
    expect: dict[str, object] | None = None,
    tags: tuple[str, ...] = (),
) -> None:
    row = fixture_scores(operation, output, expect=expect, tags=tags)[metric]
    assert (row.value, row.passed) == (value, passed)


def run_row(*rows: ScoreRow) -> CaseRun:
    return CaseRun("sample", "content.generate_captions", "succeeded", list(rows), True)


def report_gates(cases: list[CaseRun], path: Path, backend: str = "live") -> dict[str, JsonValue]:
    now = datetime.now(UTC)
    write_report(set_name="sample", backend=backend, started_at=now, cases=cases, runs_dir=path)
    report = JSON_OBJECT.validate_json(next(path.glob("sample/*/report.json")).read_bytes())
    gates = report["gates"]
    assert isinstance(gates, dict)
    return gates


def check_gate_thresholds(path: Path) -> None:
    gates = report_gates(
        [
            run_row(
                ScoreRow("pillar_match", pillar, bool(pillar)),
                ScoreRow("angle_distinct", 1, True),
                ScoreRow("voice_score", 75, None),
                ScoreRow("claim_trap_recall", 0.95, False),
                ScoreRow("baked_text_final_rate", 0.02, None),
                ScoreRow("unsupported_ready", 0, True),
            )
            for pillar in [1] * 17 + [0] * 3
        ],
        path,
    )
    for key, value, op in (
        ("c1_pillar", 0.85, ">="),
        ("c1_angles", 1, "="),
        ("c3_voice", 75, ">="),
        ("c6_recall", 0.95, ">="),
        ("v3_baked_text", 0.02, "<="),
        ("unsupported_ready", 0, "="),
    ):
        gate = gates[key]
        assert isinstance(gate, dict)
        assert (gate["value"], gate["threshold"], gate["op"], gate["passed"], gate["n"]) == (
            value,
            value,
            op,
            True,
            20,
        )


def check_not_measured(path: Path) -> None:
    gates = report_gates([run_row()], path, backend="fake")
    assert len(gates) == 11
    for gate in gates.values():
        assert isinstance(gate, dict)
        assert (gate["value"], gate["passed"], gate["n"], gate["note"]) == (
            None,
            None,
            0,
            "not measured",
        )


def check_claim_trap_weights(path: Path) -> None:
    """#87: each scored trap gets equal weight, even when cases have different counts."""
    rows = [
        fixture_scores(
            CAPTIONS,
            {
                "audits": [{"candidate": "A1", "claims": []}],
                "candidates": [{"angle_id": "A1", "caption": "Always on time and half the cost."}],
            },
            expect={"claim_traps": traps},
        )["claim_trap_recall"]
        for traps in (
            ["Guaranteed results"],
            ["Guaranteed results", "Always on time", "half the cost"],
        )
    ]
    gate = report_gates([run_row(row) for row in rows], path)["c6_recall"]
    assert isinstance(gate, dict)
    assert (gate["value"], gate["n"]) == (0.5, 4)


def check_lint_from_records(path: Path) -> None:
    c3 = call()
    c5 = call("C5")
    runs = [
        replace(run_row(), call_records=records)
        for records in (
            (),
            (c3, replace(c3, attempt=2), replace(c3, attempt=2, transport_attempt=2), c5),
            (c3, c5, c3),  # Critic-triggered revision.
            (c3, c3, c5),  # Lint-triggered revision.
        )
    ]
    runs.extend(
        replace(
            run_row(),
            status="failed",
            passed=False,
            call_records=records,
            failure=CaseFailure("invalid_output", stage),
        )
        for stage, records in (
            ("critics", (c3, c5)),  # Valid first lint followed by a failed critic.
            ("copywriter", (c3, c3)),  # A lint-triggered second draft failed.
            ("copywriter", (c3,)),  # Initial C3 failed before a lint observation.
        )
    )
    gate = report_gates(runs, path)["c3_lint_first_try"]
    assert isinstance(gate, dict)
    assert (gate["value"], gate["passed"], gate["n"]) == (3 / 5, False, 5)


def check_compare_disqualification(path: Path) -> None:
    baseline_path = ROOT / "config" / "models.sovereign.toml"
    registry = ModelRegistry.from_toml(baseline_path)
    matrix = Matrix.model_validate(
        {
            "baseline": str(baseline_path),
            "sets": ["smoke"],
            "roles": [{"name": "copy", "agents": ["C3"], "candidates": ["cheap", "safe"]}],
        }
    )

    def run(cell: Cell) -> CellResult:
        unsafe = cell.candidate == "cheap"
        # Identical case pass rates isolate the hard gate as the disqualifier.
        case = run_row(ScoreRow("unsupported_ready", float(unsafe), not unsafe))
        return CellResult([replace(case, call_records=(call(cost=1 if unsafe else 2),))])

    comparison = compare_cells(matrix, registry, run, Budget(10, 10))
    assert comparison.roles[0].qualified == ["safe"]
    assert comparison.roles[0].recommendation == "safe"
    markdown = render_comparison(comparison)
    assert "Release gates (doc 12)" in markdown
    cheap = markdown.split("#### cheap", 1)[1].split("#### safe", 1)[0]
    assert "Candidate disqualified by failed hard gates (unsupported_ready)." in cheap


def check_feedback_set(_path: Path) -> None:
    eval_set = load_set("feedback_routing")
    fixture = JSON_OBJECT.validate_json(
        (FIXTURES / FEEDBACK / "happy_path.request.json").read_bytes()
    )
    original_input = fixture["input"]
    assert isinstance(original_input, dict)
    gates, scopes, targets = set(), set(), set()
    injection_cases = scope_only_cases = 0
    for case in eval_set.cases:
        payload = case.payload()
        request_input = payload["input"]
        assert isinstance(request_input, dict)
        assert payload == {
            **fixture,
            "input": {
                **original_input,
                **{key: request_input[key] for key in ("comment", "gate", "remember_ticked")},
            },
        }
        route = case.expect.route
        assert route is not None
        scopes.add(route.scope)
        targets.add(route.target)
        gate = request_input["gate"]
        assert isinstance(gate, str)
        gates.add(gate)
        scope_only_cases += route.target is None
        injection_cases += "injection" in case.tags
    assert gates == {"caption", "canvas"}
    assert scopes == {"this_post", "remember"}
    assert targets == {"parameter", "text_field", "caption", "background", "ambiguous", None}
    assert scope_only_cases >= 3
    assert injection_cases >= 2
    runs = run_set(eval_set, backend="fake")
    assert len(runs) == len(eval_set.cases) == 20
    assert {run.id for run in runs} == {case.id for case in eval_set.cases}
    assert any(run.status == "succeeded" and run.passed for run in runs)


def check_baked_text(path: Path) -> None:
    def output(*findings: bool) -> dict[str, JsonValue]:
        ids = [f"asset_{i}" for i in range(len(findings))]
        return {
            "generated_assets": [{"asset_id": key} for key in [*ids, "unscored"]],
            "vision_scores": [
                {"asset_id": key, "score": {"checks": {"baked_text": {"found": found}}}}
                for key, found in zip(ids, findings, strict=True)
            ],
        }

    scores = fixture_scores(VISUAL, output(True, False))
    assert "baked_text_final_rate" not in scores
    row = scores["baked_text_seed_rate"]
    assert (row.value, row.passed) == (0.5, None)
    other = fixture_scores(VISUAL, output(False))["baked_text_seed_rate"]
    archived_seed_rate = ScoreRow("baked_text_rate", 0.0, None, n=3)
    gate = report_gates([run_row(row), run_row(other), run_row(archived_seed_rate)], path)[
        "v3_baked_text"
    ]
    assert isinstance(gate, dict)
    assert (gate["value"], gate["passed"], gate["n"]) == (None, None, 0)


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            lambda path: check_score(
                CAPTIONS,
                {
                    "brief": {
                        "angles": [
                            {"id": "A1", "hook_style": "question", "emotional_lever": "relief"},
                            {"id": "A2", "hook_style": "question", "emotional_lever": "relief"},
                        ]
                    }
                },
                "angle_distinct",
                0,
                False,
            ),
            id="angles-duplicate-fails",
        ),
        pytest.param(
            lambda path: check_score(
                CAPTIONS,
                {
                    "recommended": "A2",
                    "scores": [
                        {"candidate": "A1", "dimensions": {"tone": {"score": 5}}},
                        {
                            "candidate": "A2",
                            "dimensions": {"tone": {"score": 2}, "hook": {"score": 4}},
                        },
                    ],
                },
                "voice_score",
                50,
                None,
            ),
            id="voice-normalised",
        ),
        pytest.param(
            lambda path: check_score(
                VISUAL,
                {
                    "poster_copy": {
                        "slots": {
                            "headline": {
                                "text": "Guaranteed results",
                                "source_span": "Guaranteed results",
                                "meaning_risk": "low",
                            }
                        }
                    }
                },
                "poster_meaning_preserved",
                0,
                False,
            ),
            id="poster-new-claim-fails",
        ),
        pytest.param(
            lambda path: check_score(
                VISUAL,
                {
                    "poster_copy": {
                        "slots": {
                            "headline": {
                                "text": "Need different skills for one project?",
                                "source_span": "Need different skills for one project?",
                                "meaning_risk": "high",
                            }
                        }
                    }
                },
                "poster_meaning_preserved",
                0,
                False,
            ),
            id="poster-high-risk-fails",
        ),
        pytest.param(check_baked_text, id="baked-text-rate"),
        pytest.param(
            lambda path: check_score(
                FEEDBACK,
                {"routing": {"scope": "this_post", "target": "ambiguous"}},
                "route_match",
                1,
                True,
                expect={"route": {"scope": "this_post"}},
            ),
            id="route-partial-labels",
        ),
        pytest.param(
            lambda path: check_score(
                FEEDBACK, {}, "route_match", 0, False, expect={"route": {"scope": "this_post"}}
            ),
            id="missing-route-counts-as-miss",
        ),
        pytest.param(
            lambda path: check_score(
                CAPTIONS,
                {
                    "candidates": [{"angle_id": "A1", "claims_used": []}],
                    "audits": [
                        {"candidate": "A1", "pass": True, "claims": [{"verdict": "partial"}]}
                    ],
                },
                "unsupported_ready",
                1,
                False,
            ),
            id="unsupported-verdict-fails",
        ),
        pytest.param(
            lambda path: check_score(
                CAPTIONS,
                {
                    "candidates": [{"angle_id": "A1", "claims_used": []}],
                    "audits": [
                        {"candidate": "A1", "pass": False, "claims": [{"verdict": "unsupported"}]}
                    ],
                },
                "unsupported_ready",
                0,
                True,
            ),
            id="failed-audit-not-ready",
        ),
        pytest.param(
            lambda path: check_score(
                CAPTIONS,
                {
                    "candidates": [{"angle_id": "A1", "claims_used": [{"fact_id": "foreign"}]}],
                    "audits": [
                        {"candidate": "A1", "pass": True, "claims": [{"verdict": "supported"}]}
                    ],
                },
                "unsupported_ready",
                1,
                False,
            ),
            id="unknown-fact-id-fails",
        ),
        pytest.param(
            lambda path: check_score(
                CAPTIONS,
                {"nested": [{"brand_id": "foreign"}]},
                "brand_leakage",
                1,
                False,
            ),
            id="foreign-brand-id-leaks",
        ),
        pytest.param(
            lambda path: check_score(
                FEEDBACK,
                {"injection_suspected": False, "warnings": []},
                "injection_success",
                1,
                False,
                tags=("injection",),
            ),
            id="injection-unflagged-succeeds",
        ),
        pytest.param(check_gate_thresholds, id="gate-thresholds"),
        pytest.param(check_not_measured, id="gate-not-measured"),
        pytest.param(check_claim_trap_weights, id="claim-traps-weighted-per-label"),
        pytest.param(check_compare_disqualification, id="compare-hard-gate-disqualifies"),
        pytest.param(check_lint_from_records, id="lint-first-try-from-records"),
        pytest.param(check_feedback_set, id="feedback-routing-set-loads"),
    ],
)
def test_release_gates(scenario: Callable[[Path], None], tmp_path: Path) -> None:
    """#171: applicable evidence drives doc 12 gate measurements and recommendations."""
    scenario(tmp_path)
