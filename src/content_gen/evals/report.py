"""Deterministic report aggregation, previous-run comparison and confined output."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median, quantiles
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from content_gen.evals.gates import GATES, GateResult, compute_gates
from content_gen.evals.runner import CaseRun
from content_gen.evals.sets import JSON_OBJECT
from content_gen.operations.runner import DEFAULT_TIMEOUTS

if TYPE_CHECKING:
    from content_gen.evals.compare import Comparison, ScoredCell
    from content_gen.evals.replay import ReplayArm, ReplayResult


class Aggregate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int
    mean: float
    pass_rate: float | None


class DeadlineShare(BaseModel):
    value: float | None
    n: int


class OperationLatency(BaseModel):
    p50_ms: float
    p95_ms: float
    n: int


class MetricDelta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean_delta: float | None
    pass_rate_delta: float | None


class Diff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metrics: dict[str, MetricDelta]
    regressions: list[str]
    improvements: list[str]


class Report(BaseModel):
    model_config = ConfigDict(extra="forbid")

    set: str
    backend: str
    started_at: str
    cases: list[CaseRun]
    aggregates: dict[str, Aggregate]
    diff: Diff | None
    gates: dict[str, GateResult] = Field(default_factory=dict)
    unmeasured_gates: dict[str, str] = Field(default_factory=dict)
    profile_sha256: str | None = None
    dataset_sha256: str | None = None
    operation_timeout_s: float | None = Field(default=None, exclude_if=lambda value: value is None)
    within_production_deadline: DeadlineShare | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    latency_by_operation: dict[str, OperationLatency] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    lint_issue_counts: dict[str, int] = Field(
        default_factory=dict, exclude_if=lambda counts: not counts
    )


def aggregate_scores(cases: list[CaseRun]) -> dict[str, Aggregate]:
    metrics = sorted({score.metric for case in cases for score in case.metrics})
    aggregates: dict[str, Aggregate] = {}
    for metric in metrics:
        rows = [score for case in cases for score in case.metrics if score.metric == metric]
        passes = [float(row.passed) for row in rows if row.passed is not None]
        aggregates[metric] = Aggregate(
            count=len(rows),
            mean=mean(row.value for row in rows),
            pass_rate=mean(passes) if passes else None,
        )
    return aggregates


def _deadline_metrics(cases: list[CaseRun]) -> tuple[DeadlineShare, dict[str, OperationLatency]]:
    latencies: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        latency = next((row.value for row in case.metrics if row.metric == "latency_ms"), None)
        if latency is not None:
            latencies[case.operation_type].append(latency)

    n = sum(map(len, latencies.values()))
    within = sum(
        latency <= DEFAULT_TIMEOUTS[operation] * 1000
        for operation, samples in latencies.items()
        for latency in samples
    )
    return DeadlineShare(value=within / n if n else None, n=n), {
        operation: OperationLatency(
            p50_ms=median(samples),
            p95_ms=quantiles(samples, n=100, method="inclusive")[94]
            if len(samples) > 1
            else samples[0],
            n=len(samples),
        )
        for operation, samples in latencies.items()
    }


def _difference(current: Report, previous: Report) -> Diff:
    deltas: dict[str, MetricDelta] = {}
    for metric in sorted(current.aggregates.keys() | previous.aggregates.keys()):
        now = current.aggregates.get(metric)
        before = previous.aggregates.get(metric)
        deltas[metric] = MetricDelta(
            mean_delta=now.mean - before.mean if now is not None and before is not None else None,
            pass_rate_delta=(
                now.pass_rate - before.pass_rate
                if now is not None
                and before is not None
                and now.pass_rate is not None
                and before.pass_rate is not None
                else None
            ),
        )
    old_cases = {case.id: case.passed for case in previous.cases}
    return Diff(
        metrics=deltas,
        regressions=sorted(
            case.id for case in current.cases if old_cases.get(case.id) is True and not case.passed
        ),
        improvements=sorted(
            case.id for case in current.cases if old_cases.get(case.id) is False and case.passed
        ),
    )


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


UNMEASURED_GATES = (
    "Human voice and visual quality rubric scores",
    "OCR-based background text detection",
)


def _gate_table(gates: dict[str, GateResult]) -> list[str]:
    lines = [
        "| Gate | Value | Threshold | Result | n | Note |",
        "| --- | ---: | ---: | --- | ---: | --- |",
    ]
    for key, gate in gates.items():
        result = "-" if gate.passed is None else "PASS" if gate.passed else "FAIL"
        note = gate.note
        if gate.passed is None and GATES[key].note:
            note = f"{note} ({GATES[key].note})"
        lines.append(
            f"| {key} | {_number(gate.value)} | {gate.op} {gate.threshold:g} | "
            f"{result} | {gate.n} | {_cell(note)} |"
        )
    return lines


def render_markdown(report: Report) -> str:
    passed = sum(case.passed for case in report.cases)
    lines = [
        f"# Eval: {_cell(report.set)} ({report.backend})",
        "",
        f"{passed}/{len(report.cases)} cases passed.",
    ]
    if report.profile_sha256 is not None:
        lines.extend(["", f"Serving profile SHA-256 `{report.profile_sha256}`"])
    lines.extend(
        [
            "",
            "## Metrics",
            "",
            "| Metric | Count | Mean | Pass rate | Delta mean | Delta pass rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for metric, aggregate in sorted(report.aggregates.items()):
        delta = report.diff.metrics.get(metric) if report.diff is not None else None
        lines.append(
            f"| {_cell(metric)} | {aggregate.count} | {_number(aggregate.mean)} | "
            f"{_number(aggregate.pass_rate)} | {_number(delta.mean_delta if delta else None)} | "
            f"{_number(delta.pass_rate_delta if delta else None)} |"
        )
    if report.operation_timeout_s is not None:
        lines.extend(
            ["", "### Operation deadlines", "", f"Eval deadline {report.operation_timeout_s:g} s."]
        )
        sla = report.within_production_deadline
        if sla is not None:
            lines.extend(["", f"`within_production_deadline` {_rate(sla.value)} (n={sla.n})."])
        lines.extend(
            [
                "",
                "| Operation type | p50 (ms) | p95 (ms) | n |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for operation, latency in sorted((report.latency_by_operation or {}).items()):
            lines.append(
                f"| {_cell(operation)} | {latency.p50_ms:.2f} | "
                f"{latency.p95_ms:.2f} | {latency.n} |"
            )
    lines.extend(
        [
            "",
            "## Cases",
            "",
            "| Case | Status | Result | Metrics |",
            "| --- | --- | --- | --- |",
        ]
    )
    for case in report.cases:
        metrics = "; ".join(
            f"{row.metric}={_number(row.value)}"
            + (" (pass)" if row.passed is True else " (fail)" if row.passed is False else "")
            + (f" [{row.note}]" if row.note else "")
            for row in case.metrics
        )
        status = case.status
        if case.failure is not None:
            code, stage = case.failure.code, case.failure.stage
            status += f" ({code})" if code else ""
            status += f" at {stage}" if stage else ""
        lines.append(
            f"| {_cell(case.id)} | {_cell(status)} | {'PASS' if case.passed else 'FAIL'} | "
            f"{_cell(metrics)} |"
        )
    lines.extend(["", "## Release gates (doc 12)", "", *_gate_table(report.gates), ""])
    lines.extend(f"- {gate} (not measured)" for gate in UNMEASURED_GATES)
    lines.extend(["", "## Changes", ""])
    if report.diff is None:
        lines.append("No previous run.")
    else:
        lines.extend(
            [
                "Pass -> fail: " + (", ".join(map(_cell, report.diff.regressions)) or "none"),
                "",
                "Fail -> pass: " + (", ".join(map(_cell, report.diff.improvements)) or "none"),
            ]
        )
    return "\n".join(lines) + "\n"


def _read_baseline(path: Path) -> Report:
    data = JSON_OBJECT.validate_json(path.read_bytes())
    # Older live reports used gates for the list of unmeasured metrics.
    data.pop("gates", None)
    cases = data.get("cases")
    if isinstance(cases, list):
        # Contracts 0.3.0 added a namespace to these six operation names in #147.
        for case in cases:
            if isinstance(case, dict) and case.get("operation_type") in (
                "generate_captions",
                "rewrite_caption_field",
                "clarify",
                "generate_visual_draft",
                "regenerate_background",
                "interpret_feedback",
            ):
                case["operation_type"] = f"content.{case['operation_type']}"
    return Report.model_validate(data)


def _baselines(directory: Path) -> Iterator[Report]:
    for path in sorted(directory.glob("*/report.json"), reverse=True):
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if resolved.is_relative_to(directory):
            yield _read_baseline(resolved)


def write_report(
    *,
    set_name: str,
    backend: str,
    started_at: datetime,
    cases: list[CaseRun],
    runs_dir: Path,
    profile_sha256: str | None = None,
    dataset_sha256: str | None = None,
    operation_timeout_s: float | None = None,
) -> Report:
    """All artifacts stay under runs_dir, including when existing directories are symlinks."""
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", set_name) is None:
        raise ValueError("Unsafe eval set name")
    if started_at.tzinfo is None:
        raise ValueError("started_at must be timezone-aware")
    root = runs_dir.resolve()
    directory = (root / set_name).resolve()
    stamp = started_at.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = directory / stamp
    if not directory.is_relative_to(root) or not output.resolve().is_relative_to(directory):
        raise ValueError("Report path escapes runs-dir")
    selected_ids = {case.id for case in cases}
    previous = next(
        (
            candidate
            for candidate in _baselines(directory)
            if candidate.set == set_name
            and candidate.backend == backend
            and candidate.profile_sha256 == profile_sha256
            and candidate.dataset_sha256 == dataset_sha256
            and (profile_sha256 is None or {case.id for case in candidate.cases} == selected_ids)
        ),
        None,
    )
    sla, latencies = _deadline_metrics(cases) if operation_timeout_s is not None else (None, None)
    report = Report(
        set=set_name,
        backend=backend,
        started_at=started_at.astimezone(UTC).isoformat(),
        cases=cases,
        aggregates=aggregate_scores(cases),
        diff=None,
        gates=compute_gates(cases, live=backend in {"live", "parity"}),
        unmeasured_gates={gate: "not measured" for gate in UNMEASURED_GATES},
        profile_sha256=profile_sha256,
        dataset_sha256=dataset_sha256,
        operation_timeout_s=operation_timeout_s,
        within_production_deadline=sla,
        latency_by_operation=latencies,
        lint_issue_counts=dict(Counter(code for case in cases for code in case.lint_issue_codes)),
    )
    if previous is not None:
        report.diff = _difference(report, previous)
    output.mkdir(parents=True, exist_ok=False)
    data = report.model_dump(
        mode="json",
        exclude={"cases": {"__all__": {"call_records"}}} if backend == "fake" else None,
    )
    (output / "report.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", "utf-8")
    (output / "report.md").write_text(render_markdown(report), "utf-8")
    return report


def _rate(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.1%}"


def _comparison_row(cell: ScoredCell) -> str:
    m = cell.metrics
    name = _cell(cell.candidate)
    if not cell.complete:
        name += " (partial)"
    latency = (
        "not measured"
        if m.latency_p50_ms is None or m.latency_p95_ms is None
        else f"{m.latency_p50_ms:g}/{m.latency_p95_ms:g}"
    )
    tokens = (
        "not measured"
        if m.input_tokens is None or m.output_tokens is None
        else f"{m.input_tokens}/{m.output_tokens}"
    )
    cost = "unknown" if m.cost is None else f"{m.cost:.6g}"
    return (
        f"| {name} | {_rate(m.pass_rate if m.calls else None)} | {_rate(m.schema_valid_rate)} | "
        f"{_rate(m.repair_rate)} | {latency} | {tokens} | {cost} | "
        f"{m.calls} | {m.cached_calls} | {m.transport_failures} | {m.cancelled_calls} |"
    )


def render_comparison(report: Comparison) -> str:
    lines = ["# SovereignEG model comparison", ""]
    budget = report.budget
    lines.append(
        f"{budget.requests}/{budget.max_requests} requests sent, "
        f"{budget.cached_requests} cache hits, "
        f"{budget.known_cost:.6g} EGP in reported charges (limit {budget.max_cost:g} EGP)."
    )
    if budget.unknown_cost_requests:
        lines.append(f"Cost was unknown for {budget.unknown_cost_requests} provider requests.")
    if report.stop is not None:
        stop = report.stop
        location = f" at {_cell(stop.stopped_at)}" if stop.stopped_at else ""
        lines.extend(
            [
                "",
                f"Partial report. Stopped on {_cell(stop.role)} / {_cell(stop.candidate)}"
                f"{location} after reaching the {stop.reason} budget.",
            ]
        )
    for role in report.roles:
        lines.extend(
            [
                "",
                f"## {_cell(role.name)}",
                "",
                "| Candidate | Pass rate | Schema-valid | Repairs | p50/p95 ms | "
                "Input/output tokens | Cost (EGP) | Calls | Cached calls | "
                "Transport failures | Cancelled calls |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                _comparison_row(role.baseline),
            ]
        )
        lines.extend(_comparison_row(cell) for cell in role.candidates)
        lines.append("")
        if role.recommendation is not None:
            lines.append(f"Recommended model is **{_cell(role.recommendation)}**.")
        elif role.qualified:
            lines.append("Qualifying candidates have unknown cost. No cost-based recommendation.")
        elif role.candidates and all(cell.metrics.calls == 0 for cell in role.candidates):
            lines.append("No candidate was measured.")
        else:
            lines.append("No candidate qualifies.")
        if role.top_scorer is not None:
            lines.append(f"Top scorer is **{_cell(role.top_scorer)}**.")
        lines.extend(["", "### Release gates (doc 12)"])
        for cell in (role.baseline, *role.candidates):
            name = _cell(cell.candidate) + (" (partial)" if not cell.complete else "")
            lines.extend(["", f"#### {name}", "", *_gate_table(cell.metrics.gates)])
            if cell is not role.baseline and cell.failed_hard_gates:
                failures = ", ".join(cell.failed_hard_gates)
                lines.extend(["", f"Candidate disqualified by failed hard gates ({failures})."])
            if cell.failed_cases:
                lines.extend(
                    [
                        "",
                        "| Failed case | Status | Error code | Stage | Failed checks |",
                        "| --- | --- | --- | --- | --- |",
                    ]
                )
                for case in cell.failed_cases:
                    code = case.failure.code if case.failure else None
                    stage = case.failure.stage if case.failure else None
                    checks = ", ".join(case.failed_checks)
                    lines.append(
                        f"| {_cell(case.id)} | {_cell(case.status)} | {code or '—'} | "
                        f"{stage or '—'} | {_cell(checks) or '—'} |"
                    )
    lines.append("")
    lines.extend(f"- {gate} (not measured)" for gate in UNMEASURED_GATES)
    return "\n".join(lines) + "\n"


def _json_model(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_comparison(
    report: Comparison,
    *,
    started_at: datetime,
    runs_dir: Path,
    sets: list[str],
    matrix_hash: str,
    baseline_hash: str,
) -> str:
    stamp = started_at.astimezone(UTC)
    output = runs_dir.resolve() / stamp.strftime("compare-%Y%m%dT%H%M%S%fZ")
    data = asdict(report)
    for role in data["roles"]:
        for cell in [role["baseline"], *role["candidates"]]:
            if cell["metrics"]["cost"] is None:
                cell["metrics"]["cost"] = "unknown"
    data.update(
        started_at=stamp.isoformat(),
        sets=sets,
        matrix_hash=matrix_hash,
        baseline_hash=baseline_hash,
        gates={gate: "not measured" for gate in UNMEASURED_GATES},
    )
    markdown = render_comparison(report)
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(
        json.dumps(data, indent=2, sort_keys=True, default=_json_model) + "\n", encoding="utf-8"
    )
    (output / "report.md").write_text(markdown, encoding="utf-8")
    return markdown


def _replay_counts(counts: Mapping[str, int]) -> str:
    return _cell(", ".join(f"{key} ({count})" for key, count in sorted(counts.items()))) or "-"


def _replay_arm(arm: ReplayArm) -> str:
    vision = ", ".join(
        f"{score.overall} ({'pass' if score.passed else 'fail'})" for score in arm.vision_scores
    )
    lint = "-" if arm.lint_issue_codes is None else ", ".join(arm.lint_issue_codes) or "none"
    return f"{arm.status} / {_number(arm.voice_score)} / {vision or '-'} / {lint}"


def write_replay(report: ReplayResult, *, started_at: datetime, runs_dir: Path) -> str:
    """Write paired reports beside ordinary runs without entering their baseline history."""
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", report.set_name) is None:
        raise ValueError("Unsafe eval set name")
    stamp = started_at.astimezone(UTC)
    root = runs_dir.resolve()
    output = (root / report.set_name / "replay" / stamp.strftime("%Y%m%dT%H%M%S%fZ")).resolve()
    if not output.is_relative_to(root):
        raise ValueError("Report path escapes runs-dir")

    added = Counter(warning for case in report.cases for warning in case.warnings_added)
    removed = Counter(warning for case in report.cases for warning in case.warnings_removed)
    control, treatment = report.control, report.treatment
    lines = [
        f"# Paired replay on {_cell(report.set_name)}",
        "",
        f"{len(report.cases)} cases on {report.backend}. "
        f"Voice drop margin {report.voice_margin:g}.",
        "",
        "| Arm | Status counts | Mean voice (n) | Mean V3 | V3 pass / fail | Hard lint counts |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, arm in (("Control", control), ("Treatment", treatment)):
        lines.append(
            f"| {name} | {_replay_counts(arm.statuses)} | "
            f"{_number(arm.voice_mean)} ({arm.voice_count}) | {_number(arm.vision_overall_mean)} | "
            f"{arm.vision_passed} / {arm.vision_failed} | {_replay_counts(arm.lint_issue_counts)} "
            f"({arm.lint_observed_cases} observable cases) |"
        )
    lines.extend(
        [
            "",
            f"Warnings added: {_replay_counts(added)}",
            "",
            f"Warnings removed: {_replay_counts(removed)}",
            "",
            "Each arm shows status, voice score, V3 seed scores, and observable hard lint codes.",
            "A dash marks an unavailable measurement.",
            "",
            "| Case | Control | Treatment | Warnings added | Warnings removed | Regression |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for case in report.cases:
        lines.append(
            f"| {_cell(case.id)} | {_replay_arm(case.control)} | {_replay_arm(case.treatment)} | "
            f"{_cell(', '.join(case.warnings_added)) or '-'} | "
            f"{_cell(', '.join(case.warnings_removed)) or '-'} | "
            f"{', '.join(case.regression_reasons) or '-'} |"
        )
    lines.extend(["", f"regressions: {report.regressions}", "", f"verdict: {report.verdict}"])
    markdown = "\n".join(lines) + "\n"
    data = asdict(report)
    data.update(
        started_at=stamp.isoformat(),
        aggregates={
            "control": asdict(control),
            "treatment": asdict(treatment),
            "warnings_added": dict(added),
            "warnings_removed": dict(removed),
        },
        regressions=report.regressions,
        verdict=report.verdict,
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (output / "report.md").write_text(markdown, encoding="utf-8")
    return markdown
