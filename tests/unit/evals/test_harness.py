"""Public CLI and set-validation scenarios protecting #83."""

import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

import pytest

from content_gen.evals.cli import main
from content_gen.evals.report import Report
from content_gen.evals.sets import load_set

SMOKE = Path(__file__).resolve().parents[3] / "evals" / "sets" / "smoke.jsonl"


def reports(runs_dir: Path) -> list[Report]:
    return [
        Report.model_validate_json(path.read_text("utf-8"))
        for path in sorted((runs_dir / "smoke").glob("*/report.json"))
    ]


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
    report = reports(runs_dir)[0]
    cases = load_set(SMOKE).cases
    assert len(report.cases) == len(cases) == 6
    assert {row.id: row.status for row in report.cases} == {
        case.id: case.expect.status for case in cases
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


def test_regression(tmp_path: Path) -> None:
    """#83: repeated runs have stable pass/fail; only a passing-to-failing case gates the CLI."""
    runs_dir = tmp_path / "runs"
    args = ["run", "smoke", "--backend", "fake", "--runs-dir", str(runs_dir)]
    assert main(args) == 0
    assert main(args) == 0
    second = reports(runs_dir)[1]
    assert second.diff is not None
    assert second.diff.regressions == second.diff.improvements == []
    for metric, delta in second.diff.metrics.items():
        if metric != "latency_ms":
            assert delta.mean_delta == 0
        if delta.pass_rate_delta is not None:
            assert delta.pass_rate_delta == 0

    lines = [json.loads(line) for line in SMOKE.read_text("utf-8").splitlines()]
    lines[0]["expect"]["status"] = "failed"
    modified = tmp_path / "smoke.jsonl"
    modified.write_text("\n".join(json.dumps(line) for line in lines) + "\n", "utf-8")
    args[1] = str(modified)
    assert main([*args, "--fail-on-regression"]) == 1
    third = reports(runs_dir)[2]
    assert third.diff is not None
    assert third.diff.regressions == [lines[0]["id"]]
    assert third.diff.improvements == []
    assert third.diff.metrics["status_match"].pass_rate_delta == pytest.approx(-1 / 6)
    assert not next(case for case in third.cases if case.id == lines[0]["id"]).passed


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
    """#83: unconfigured vllm refuses with exit 2 rather than making network calls."""
    assert main(["run", "smoke", "--backend", "vllm", "--runs-dir", str(tmp_path)]) == 2
    assert "vllm backend not configured yet (see #9 / ModelRegistry)" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
