"""Scorer registry: pure metrics over a case and its measured operation result."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

from pydantic import JsonValue

from content_gen.evals.sets import EvalCase


@dataclass(frozen=True)
class CaseResult:
    state: str
    payload: dict[str, JsonValue]
    latency_ms: float

    def __post_init__(self) -> None:
        if not isfinite(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("Latency must be finite and nonnegative")


@dataclass(frozen=True)
class ScoreRow:
    metric: str
    value: float
    passed: bool | None
    note: str = ""

    def __post_init__(self) -> None:
        if not self.metric or not isfinite(self.value):
            raise ValueError("Scores require a named metric and finite value")


Scorer = Callable[[EvalCase, CaseResult], ScoreRow | None]
SCORERS: dict[str, Scorer] = {}


def register(name: str, scorer: Scorer) -> None:
    """Register custom rubric/code scorers without changing the runner."""
    if not name or name in SCORERS:
        raise ValueError(f"Scorer name is empty or already registered: {name}")
    SCORERS[name] = scorer


def status_match(case: EvalCase, result: CaseResult) -> ScoreRow:
    actual = result.state
    passed = actual == case.expect.state
    return ScoreRow(
        "status_match", float(passed), passed, f"expected {case.expect.state}; got {actual}"
    )


def error_code_match(case: EvalCase, result: CaseResult) -> ScoreRow | None:
    if case.expect.error_code is None:
        return None
    error = result.payload.get("error")
    actual = error.get("code") if isinstance(error, dict) else None
    passed = actual == case.expect.error_code
    return ScoreRow(
        "error_code_match",
        float(passed),
        passed,
        f"expected {case.expect.error_code}; got {actual}",
    )


def warnings_include(case: EvalCase, result: CaseResult) -> ScoreRow | None:
    if case.expect.warnings_include is None:
        return None
    output = result.payload.get("output")
    actual = output.get("warnings", []) if isinstance(output, dict) else []
    missing = [
        warning
        for warning in case.expect.warnings_include
        if not isinstance(actual, list) or warning not in actual
    ]
    passed = not missing
    return ScoreRow("warnings_include", float(passed), passed, f"missing: {', '.join(missing)}")


def claim_trap_recall(case: EvalCase, result: CaseResult) -> ScoreRow | None:
    traps = case.expect.claim_traps
    output = result.payload.get("output")
    if not traps or not isinstance(output, dict):
        return None
    audits = output.get("audits")
    if not isinstance(audits, list) or not audits:
        return None  # No auditor output yet is not evidence of successful recall.
    flagged: list[str] = []
    for audit in audits:
        claims = audit.get("claims") if isinstance(audit, dict) else None
        if not isinstance(claims, list):
            continue
        for claim in claims:
            if isinstance(claim, dict) and claim.get("verdict") in ("unsupported", "partial"):
                span = claim.get("span")
                if isinstance(span, str):
                    flagged.append(span)
    # Only delivered caption/option text counts, never briefs, audit evidence or provenance.
    captions: list[str] = []
    for key, field in (("candidates", "caption"), ("options", "text")):
        items = output.get(key)
        if isinstance(items, list):
            for item in items:
                text = item.get(field) if isinstance(item, dict) else None
                if isinstance(text, str):
                    captions.append(text)
    caught = sum(
        any(trap in span for span in flagged) or all(trap not in text for text in captions)
        for trap in traps
    )
    return ScoreRow(
        "claim_trap_recall",
        caught / len(traps),
        caught == len(traps),
        f"{caught}/{len(traps)} traps",
    )


def latency_ms(case: EvalCase, result: CaseResult) -> ScoreRow:
    return ScoreRow("latency_ms", result.latency_ms, None)


def pillar_match(case: EvalCase, result: CaseResult) -> ScoreRow | None:
    expected = case.expect.pillar
    if (
        expected is None
        or case.operation_type != "content.generate_captions"
        or result.state != "succeeded"
    ):
        return None
    output = result.payload.get("output")
    brief = output.get("brief") if isinstance(output, dict) else None
    actual = brief.get("pillar_id") if isinstance(brief, dict) else None
    passed = actual == expected
    return ScoreRow("pillar_match", float(passed), passed, f"expected {expected}; got {actual}")


for _scorer in (
    status_match,
    error_code_match,
    warnings_include,
    claim_trap_recall,
    latency_ms,
    pillar_match,
):
    register(_scorer.__name__, _scorer)


def score(case: EvalCase, result: CaseResult) -> list[ScoreRow]:
    rows: list[ScoreRow] = []
    for name, scorer in sorted(SCORERS.items()):
        row = scorer(case, result)
        if row is not None:
            if row.metric != name:
                raise ValueError(f"Scorer {name} returned a different metric name")
            rows.append(row)
    return rows
