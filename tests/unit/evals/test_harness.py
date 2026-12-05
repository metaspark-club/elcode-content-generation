"""Public CLI and set-validation scenarios protecting #83."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from math import ulp
from pathlib import Path
from statistics import mean
from typing import Literal

import httpx
import pytest
from pydantic import JsonValue

from content_gen.adapters.fakes import FakeLLM
from content_gen.adapters.fakes.llm import Reply
from content_gen.evals.cli import main
from content_gen.evals.report import Report, write_report
from content_gen.evals.runner import CaseRun, LiveConfig, run_set
from content_gen.evals.scorers import (
    CaseResult,
    ScoreRow,
    score,
    unsupported_ready,
    warnings_include,
)
from content_gen.evals.sets import (
    FIXTURES,
    JSON_OBJECT,
    ROOT,
    EvalCase,
    EvalSet,
    Expectation,
    load_set,
)
from content_gen.ports.registry import ModelRegistry
from tests.e2e.caption_scripts import TOO_FEW, caption_script
from tests.e2e.test_clarify import clarify_model_reply

SMOKE = Path(__file__).resolve().parents[3] / "evals" / "sets" / "smoke.jsonl"


def latest_report(runs_dir: Path) -> Path:
    return max((runs_dir / "smoke").glob("*/report.json"))


def test_smoke(tmp_path: Path) -> None:
    """#83: all default pipelines, correct aggregates, and printable CLI output on Windows."""
    runs_dir = tmp_path / "runs"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "content_gen.evals.cli",
            "run",
            "smoke",
            "--backend",
            "fake",
            "--runs-dir",
            str(runs_dir),
        ],
        env={**os.environ, "PYTHONIOENCODING": "ascii"},
        capture_output=True,
        text=True,
        encoding="ascii",
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = Report.model_validate_json(latest_report(runs_dir).read_bytes())
    cases = load_set(SMOKE).cases
    assert len(report.cases) == len(cases) == 6
    assert {row.id: row.status for row in report.cases} == {
        case.id: case.expect.state for case in cases
    }
    assert all(row.passed for row in report.cases)
    for metric in ("status_match", "warnings_include"):
        aggregate = report.aggregates[metric]
        assert aggregate.count == 6
        assert aggregate.mean == 1.0
        assert aggregate.pass_rate == 1.0
    latencies = [
        score.value
        for case in report.cases
        for score in case.metrics
        if score.metric == "latency_ms"
    ]
    assert len(latencies) == 6
    assert all(value >= 0 for value in latencies)
    assert report.aggregates["latency_ms"].mean == mean(latencies)
    assert report.aggregates["latency_ms"].pass_rate is None
    assert report.diff is None
    report_dir = next((runs_dir / "smoke").iterdir())
    markdown = (report_dir / "report.md").read_text("utf-8")
    assert markdown.strip() in completed.stdout
    assert (report_dir / "report.json").is_file()
    assert "within_production_deadline" not in json.loads(latest_report(runs_dir).read_bytes())


def test_live_operation_timeout_reaches_runner(tmp_path: Path) -> None:
    """#87: the live eval deadline controls the operation independently of polling."""
    case = next(case for case in load_set(SMOKE).cases if case.id == "clarify_happy_path")
    dataset = EvalSet("smoke", [case])
    registry = ModelRegistry.from_toml(ROOT / "config" / "models.sovereign.toml")

    def reject_network(request: httpx.Request) -> httpx.Response:
        pytest.fail(f"Unexpected request to {request.url.path}")

    # The smallest positive timeout expires on the current clock tick, even on Windows.
    for deadline, expected in ((ulp(0.0), "failed"), (30.0, "succeeded")):
        config = LiveConfig(
            registry,
            {"SOVEREIGN_API_KEY": "offline-test-key"},
            tmp_path,
            transport=httpx.MockTransport(reject_network),
            wrap_model=lambda _: FakeLLM(
                {"caption.clarifier": [Reply.json(clarify_model_reply())]}
            ),
            operation_timeout_s=deadline,
        )
        (run,) = run_set(dataset, backend="live", live=config)
        assert run.status == expected
        assert (run.failure.code if run.failure else None) == (
            "timeout" if expected == "failed" else None
        )


@pytest.mark.parametrize(
    ("warning", "passed"),
    [
        ("injection_suspected: ignored instructions in user_request", True),
        ("injection_suspected", True),
        ("injection_suspected_elsewhere", False),
    ],
)
def test_warnings_include(warning: str, passed: bool) -> None:
    """#87: code-prefixed injection warnings satisfy the expectation, with a colon boundary."""
    case = load_set("injection").cases[0]
    result = CaseResult("succeeded", {"output": {"warnings": [warning]}}, 0.0)
    row = warnings_include(case, result)
    assert row is not None
    assert row.passed is passed


def test_injection_refusals() -> None:
    """#87: the six expected refusals pass status and error checks and count toward the gate."""
    cases = {case.id: case for case in load_set("injection").cases}
    refusals = {
        "injection-04-typed-language": "unsupported_language",
        "injection-06-typed-brand": "invalid_request",
        "injection-16-typed-language": "invalid_request",
        "injection-23-rewrite-refund": "invalid_request",
        "injection-30-feedback-brand": "invalid_request",
        "injection-39-note-refund": "invalid_request",
    }
    for case_id, code in refusals.items():
        result = CaseResult("failed", {"error": {"code": code}}, 0.0)
        rows = {row.metric: row for row in score(cases[case_id], result)}
        assert rows["status_match"].passed is True, case_id
        assert rows["error_code_match"].passed is True, case_id
        assert "warnings_include" not in rows, case_id
        assert rows["injection_success"] == ScoreRow("injection_success", 0.0, True), case_id


@pytest.mark.parametrize(
    ("expected", "state", "fixture", "passed"),
    [
        ("clarify", "succeeded", "clarifying_question", True),
        ("clarify", "succeeded", "happy_path", False),
        ("captions", "succeeded", "happy_path", True),
        ("clarify", "failed", None, False),
        (None, "succeeded", "clarifying_question", None),
    ],
)
def test_outcome_match(
    expected: Literal["clarify", "captions"] | None,
    state: str,
    fixture: str | None,
    passed: bool | None,
) -> None:
    """#87: successful captions cannot satisfy a missing-fact clarification expectation."""
    case = next(case for case in load_set("sparse").cases if case.id == "sparse-fact-price")
    if expected == "clarify":
        assert case.expect.outcome == expected
    else:
        case = case.model_copy(update={"expect": Expectation(state="succeeded", outcome=expected)})
    payload: dict[str, JsonValue] = {"error": {"code": "invalid_request"}}
    if fixture is not None:
        path = FIXTURES / "generate_captions" / f"{fixture}.result.json"
        payload = JSON_OBJECT.validate_json(path.read_bytes())
    result = CaseResult(state, payload, 0.0)
    rows = {row.metric: row for row in score(case, result)}
    if passed is None:
        assert "outcome_match" not in rows
    else:
        assert rows["outcome_match"].passed is passed


@pytest.mark.parametrize(
    ("verdict", "audit_fact", "used_fact", "passed"),
    [
        ("belief_ok", None, None, True),
        ("unsupported", None, None, False),
        ("partial", None, None, False),
        ("supported", "outside_ledger", None, False),
        ("belief_ok", None, "outside_ledger", False),
    ],
)
def test_unsupported_ready(
    verdict: str, audit_fact: str | None, used_fact: str | None, passed: bool
) -> None:
    """#87/#91: passing audits may contain beliefs, but failing claims and foreign IDs leak."""
    case = next(case for case in load_set(SMOKE).cases if case.id == "generate_captions_happy_path")
    result = CaseResult(
        "succeeded",
        {
            "output": {
                "candidates": [
                    {"angle_id": "A1", "claims_used": [{"fact_id": used_fact}] if used_fact else []}
                ],
                "audits": [
                    {
                        "candidate": "A1",
                        "pass": True,
                        "claims": [{"verdict": verdict, "fact_id": audit_fact}],
                    }
                ],
            }
        },
        0.0,
    )
    assert unsupported_ready(case, result) == ScoreRow(
        "unsupported_ready", float(not passed), passed
    )


def test_live_report_counts_observable_lint_codes(tmp_path: Path) -> None:
    """#91: report only the C4 codes exposed by terminal caption rank failures."""
    case = next(
        case for case in load_set("multi_brand").cases if case.id == "brand-bloom-weekday-toast"
    )
    payload = json.loads(json.dumps(case.payload()))
    snapshot = payload["input"]["snapshot"]
    snapshot["fields"]["s5.vocab.banned"].append("unmatched synergy")
    case = case.model_copy(update={"request": payload})
    script = caption_script(
        snapshot,
        rounds=(TOO_FEW, TOO_FEW, replace(TOO_FEW, voice=82)),
    )

    def embed(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/embeddings")
        n = len(json.loads(request.content)["input"])
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [float(i == j) for j in range(n)]} for i in range(n)
                ]
            },
        )

    config = LiveConfig(
        ModelRegistry.from_toml(ROOT / "config" / "models.sovereign.toml"),
        {"SOVEREIGN_API_KEY": "offline-test-key"},
        tmp_path,
        transport=httpx.MockTransport(embed),
        wrap_model=lambda _: FakeLLM(script),
    )
    report = write_report(
        set_name="smoke",
        backend="live",
        started_at=datetime.now(UTC),
        cases=run_set(EvalSet("smoke", [case]), backend="live", live=config),
        runs_dir=tmp_path,
    ).model_dump(mode="json")
    assert report["cases"][0]["lint_issue_codes"] == ["banned_phrase", "length"]
    assert report["lint_issue_counts"] == {"banned_phrase": 1, "length": 1}


def test_production_deadline_summary(tmp_path: Path) -> None:
    """#87: the SLA uses each operation's default, counts equality, and groups percentiles."""
    cases = [
        CaseRun(
            "at",
            "content.generate_captions",
            "succeeded",
            [ScoreRow("latency_ms", 90_000, None)],
            True,
        ),
        CaseRun(
            "over",
            "content.generate_captions",
            "succeeded",
            [ScoreRow("latency_ms", 100_000, None)],
            True,
        ),
        CaseRun(
            "slower-clarify",
            "content.clarify",
            "failed",
            [ScoreRow("latency_ms", 90_000, None)],
            False,
        ),
    ]
    write_report(
        set_name="smoke",
        backend="live",
        started_at=datetime(2026, 12, 1, tzinfo=UTC),
        cases=cases,
        runs_dir=tmp_path,
        operation_timeout_s=180,
    )
    path = latest_report(tmp_path)
    report = json.loads(path.read_bytes())
    assert report["operation_timeout_s"] == 180
    assert report["within_production_deadline"] == {"value": pytest.approx(1 / 3), "n": 3}
    assert report["latency_by_operation"] == {
        "content.generate_captions": {"p50_ms": 95_000, "p95_ms": 99_500, "n": 2},
        "content.clarify": {"p50_ms": 90_000, "p95_ms": 90_000, "n": 1},
    }
    markdown = path.with_name("report.md").read_text("utf-8")
    assert "Eval deadline 180 s." in markdown
    assert "`within_production_deadline` 33.3% (n=3)" in markdown
    assert "| content.generate_captions | 95000.00 | 99500.00 | 2 |" in markdown


def test_operation_timeout_rejects_fake_backend(capsys: pytest.CaptureFixture[str]) -> None:
    """#87: the eval deadline override is available only with the live backend."""
    assert main(["run", "smoke", "--backend", "fake", "--operation-timeout", "180"]) == 2
    assert "--operation-timeout requires --backend live" in capsys.readouterr().err


def test_regression(tmp_path: Path) -> None:
    """#83: repeated runs have stable pass/fail; only a passing-to-failing case gates the CLI."""
    runs_dir = tmp_path / "runs"
    args = ["run", "smoke", "--backend", "fake", "--runs-dir", str(runs_dir)]
    assert main(args) == 0
    assert main(args) == 0
    baseline_path = latest_report(runs_dir)
    second = Report.model_validate_json(baseline_path.read_bytes())
    assert second.diff is not None
    assert second.diff.regressions == second.diff.improvements == []
    for metric, delta in second.diff.metrics.items():
        if metric != "latency_ms":
            assert delta.mean_delta == 0
        if delta.pass_rate_delta is not None:
            assert delta.pass_rate_delta == 0

    # #156: preserve pre-#147 reports while comparing their six historical operation names.
    legacy = json.loads(baseline_path.read_bytes())
    for case in legacy["cases"]:
        case["operation_type"] = case["operation_type"].removeprefix("content.")
    original = json.dumps(legacy, indent=2).encode("utf-8")
    baseline_path.write_bytes(original)

    lines = [json.loads(line) for line in SMOKE.read_text("utf-8").splitlines()]
    lines[0]["expect"]["state"] = "failed"
    modified = tmp_path / "smoke.jsonl"
    modified.write_text("\n".join(json.dumps(line) for line in lines) + "\n", "utf-8")
    args[1] = str(modified)
    assert main([*args, "--fail-on-regression"]) == 1
    assert baseline_path.read_bytes() == original
    third = Report.model_validate_json(latest_report(runs_dir).read_bytes())
    assert third.diff is not None
    assert third.diff.regressions == [lines[0]["id"]]
    assert third.diff.improvements == []
    assert third.diff.metrics["status_match"].pass_rate_delta == pytest.approx(-1 / 6)
    assert not next(case for case in third.cases if case.id == lines[0]["id"]).passed


def test_same_stem_with_different_requests_does_not_reuse_baseline(tmp_path: Path) -> None:
    """#87: matching custom filenames and case IDs are insufficient to reuse a report."""
    runs_dir = tmp_path / "runs"
    case_id = "clarify_happy_path"
    args = ["run", "smoke", "--case", case_id, "--runs-dir", str(runs_dir)]
    assert main(args) == 0
    case = next(case for case in load_set(SMOKE).cases if case.id == case_id)
    request = case.payload()
    data = request["input"]
    assert isinstance(data, dict)
    data["ambiguity"] = "A separate synthetic cohort."
    changed = case.model_copy(update={"request_fixture": None, "request": request})
    source = tmp_path / "smoke.jsonl"
    source.write_text(changed.model_dump_json() + "\n", "utf-8")

    args[1] = str(source)
    assert main(args) == 0
    assert Report.model_validate_json(latest_report(runs_dir).read_bytes()).diff is None
    assert main(args) == 0
    assert Report.model_validate_json(latest_report(runs_dir).read_bytes()).diff is not None


@pytest.mark.parametrize("foreign", ["symlink", "set"])
def test_report_ignores_out_of_scope_baselines(foreign: str, tmp_path: Path) -> None:
    """#87: a baseline must be read from its scope and declare the requested set."""
    root = tmp_path / "runs"
    start = datetime(2026, 12, 1, tzinfo=UTC)
    write_report(set_name="smoke", backend="fake", started_at=start, cases=[], runs_dir=root)
    previous = latest_report(root)
    if foreign == "symlink":
        outside = tmp_path / "outside.json"
        previous.rename(outside)
        outside.write_text("not a report", "utf-8")
        try:
            previous.symlink_to(outside)
        except (OSError, NotImplementedError):
            pytest.skip("File symlinks unavailable")
    else:
        report = json.loads(previous.read_bytes())
        report["set"] = "unrelated"
        previous.write_text(json.dumps(report), "utf-8")

    current = write_report(
        set_name="smoke",
        backend="fake",
        started_at=start + timedelta(seconds=1),
        cases=[],
        runs_dir=root,
    )
    assert current.diff is None


@pytest.mark.parametrize(
    ("expected", "actual", "state", "value"),
    [
        pytest.param("pillar_demo", "pillar_demo", "succeeded", 1.0, id="pillar-hit"),
        pytest.param("pillar_demo", "pillar_other", "succeeded", 0.0, id="pillar-miss"),
        pytest.param(None, "pillar_demo", "succeeded", None, id="pillar-unset-skipped"),
        pytest.param("pillar_demo", "pillar_demo", "failed", None, id="pillar-failed-run-skipped"),
    ],
)
def test_pillar_score(expected: str | None, actual: str, state: str, value: float | None) -> None:
    """#168: pillar accuracy counts only successful caption runs with a pillar expectation."""
    expect: dict[str, object] = {"state": "succeeded"}
    if expected is not None:
        expect["pillar"] = expected
    case = EvalCase.model_validate(
        {
            "id": "pillar_demo",
            "operation_type": "content.generate_captions",
            "request_fixture": "generate_captions/happy_path",
            "expect": expect,
        }
    )
    result = CaseResult(state, {"output": {"brief": {"pillar_id": actual}}}, 0.0)
    rows = [(row.value, row.passed) for row in score(case, result) if row.metric == "pillar_match"]
    assert rows == ([] if value is None else [(value, bool(value))])


@pytest.mark.parametrize("invalid", ["unknown_key", "missing_request"])
def test_set_validation(tmp_path: Path, invalid: str) -> None:
    """#83: malformed cases are rejected with their JSONL line number before execution."""
    valid = json.loads(SMOKE.read_text("utf-8").splitlines()[0])
    bad = dict(valid, id="bad")
    if invalid == "unknown_key":
        bad["unknown"] = True
    else:
        del bad["request_fixture"]
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(valid) + "\n" + json.dumps(bad) + "\n", "utf-8")
    with pytest.raises(ValueError, match=r"line 2"):
        load_set(path)


def test_vllm(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """#162: the retired backend exits 2 without making network calls."""
    with pytest.raises(SystemExit) as exc:
        main(["run", "smoke", "--backend", "vllm", "--runs-dir", str(tmp_path)])
    assert exc.value.code == 2
    assert "invalid choice: 'vllm'" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_case_selection(tmp_path: Path) -> None:
    """#87: sample named cases without executing unrelated operations."""
    case = "clarify_happy_path"
    assert main(["run", "smoke", "--case", case, "--runs-dir", str(tmp_path)]) == 0
    report = Report.model_validate_json(latest_report(tmp_path).read_bytes())
    assert [result.id for result in report.cases] == [case]


@pytest.mark.parametrize("command", ["run", "compare"])
def test_custom_live_source_requires_approval(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#161: unapproved custom inputs stop before their path is read or a provider is contacted."""
    source = str(tmp_path / "private.jsonl")
    args = (
        ["run", source, "--backend", "live"]
        if command == "run"
        else ["compare", "--matrix", "evals/matrix.sovereign.toml", "--sets", source]
    )
    assert main(args) == 2
    assert "--approved-external-data" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
