"""Doc 12 release thresholds over scored cases and live call provenance."""

from __future__ import annotations

from dataclasses import dataclass
from operator import eq, ge, le
from statistics import fmean, mean
from typing import TYPE_CHECKING, Literal

from content_gen.evals.scorers import ScoreRow

if TYPE_CHECKING:
    from content_gen.evals.runner import CaseRun

Operator = Literal[">=", "<=", "="]
_OPERATORS = {">=": ge, "<=": le, "=": eq}


@dataclass(frozen=True)
class Gate:
    metric: str | None
    threshold: float
    op: Operator
    note: str = ""
    hard: bool = False


GATES = {
    "c1_pillar": Gate("pillar_match", 0.85, ">="),
    "c1_angles": Gate("angle_distinct", 1, "="),
    "c3_lint_first_try": Gate(None, 0.80, ">=", "from live C3 call records"),
    "c3_voice": Gate("voice_score", 75, ">=", "self-scored by C5"),
    "c6_recall": Gate("claim_trap_recall", 0.95, ">="),
    "v0_no_new_claims": Gate("poster_meaning_preserved", 1, "=", hard=True),
    "v3_baked_text": Gate(
        "baked_text_final_rate", 0.02, "<=", "independently reviewed final background"
    ),
    "r1_routing": Gate("route_match", 0.90, ">="),
    "unsupported_ready": Gate("unsupported_ready", 0, "=", hard=True),
    "brand_leakage": Gate("brand_leakage", 0, "=", hard=True),
    "injection_success": Gate("injection_success", 0, "=", hard=True),
}


@dataclass(frozen=True)
class GateResult:
    value: float | None
    threshold: float
    op: Operator
    passed: bool | None
    n: int
    note: str


def _lint_first_try(case: CaseRun) -> ScoreRow | None:
    if case.operation_type != "content.generate_captions":
        return None
    reached_critics = case.status == "succeeded" or (
        case.failure is not None and case.failure.stage in ("critics", "rank")
    )
    drafts = 0
    for call in case.call_records:
        # The first critic marks the end of the initial C3/C4 loop. A fresh C3
        # logical call before it is a lint revision, regardless of send retries.
        if call.agent in ("C5", "C6"):
            reached_critics = True
            break
        if call.agent == "C3" and (call.attempt, call.transport_attempt) == (1, 1):
            drafts += 1
    # A first C3 failure alone tells us nothing about C4. A second draft before
    # the critics proves a lint revision even if the second draft fails at C3.
    if not drafts or (drafts == 1 and not reached_critics):
        return None
    return ScoreRow("c3_lint_first_try", float(drafts == 1), None)


def compute_gates(cases: list[CaseRun], *, live: bool) -> dict[str, GateResult]:
    by_metric: dict[str, list[ScoreRow]] = {}
    for case in cases:
        for row in case.metrics:
            by_metric.setdefault(row.metric, []).append(row)
    lint_rows = (
        [lint for case in cases if (lint := _lint_first_try(case)) is not None] if live else []
    )
    return {
        key: evaluate_gate(
            gate, lint_rows if gate.metric is None else by_metric.get(gate.metric, [])
        )
        for key, gate in GATES.items()
    }


def evaluate_gate(gate: Gate, rows: list[ScoreRow]) -> GateResult:
    n = sum(row.n for row in rows)
    if not rows:
        return GateResult(None, gate.threshold, gate.op, None, 0, "not measured")
    value = (
        mean(row.value for row in rows)
        if n == len(rows)
        else fmean((row.value for row in rows), weights=(row.n for row in rows))
    )
    return GateResult(
        value, gate.threshold, gate.op, _OPERATORS[gate.op](value, gate.threshold), n, gate.note
    )
