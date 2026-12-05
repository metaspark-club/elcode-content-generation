"""Observations and regression rules for a paired replay."""

from collections import Counter
from dataclasses import dataclass
from math import isclose
from statistics import mean
from typing import Literal

from content_gen.agents.c4_checks import IssueCode
from content_gen.evals.scorers import CaseResult, ScoreRow, _get
from content_gen.evals.sets import OperationType


@dataclass(frozen=True)
class VisionScore:
    overall: int
    passed: bool
    seed: int | None


@dataclass(frozen=True)
class ReplayArm:
    status: str
    voice_score: float | None
    vision_scores: tuple[VisionScore, ...]
    vision_overall: int | None
    vision_pass: bool | None
    warnings: tuple[str, ...]
    lint_issue_codes: tuple[IssueCode, ...] | None

    @classmethod
    def observe(
        cls, result: CaseResult, metrics: list[ScoreRow], lint: tuple[IssueCode, ...] | None
    ) -> "ReplayArm":
        output = _get(result.payload, "output")
        warnings = _get(output, "warnings")
        assets = _get(output, "generated_assets")
        seeds = {
            key: seed
            for asset in (assets if isinstance(assets, list) else [])
            if isinstance(key := _get(asset, "asset_id"), str)
            and type(seed := _get(asset, "seed")) is int
        }
        rows = _get(output, "vision_scores")
        vision = tuple(
            VisionScore(overall, passed, seeds.get(str(_get(row, "asset_id"))))
            for row in (rows if isinstance(rows, list) else [])
            if type(overall := _get(row, "score", "overall")) is int
            and isinstance(passed := _get(row, "score", "pass"), bool)
        )
        best = max(vision, key=lambda score: (score.passed, score.overall), default=None)
        return cls(
            status=result.state,
            voice_score=next((row.value for row in metrics if row.metric == "voice_score"), None),
            vision_scores=vision,
            vision_overall=best.overall if best is not None else None,
            vision_pass=best.passed if best is not None else None,
            warnings=tuple(w for w in warnings if isinstance(w, str))
            if isinstance(warnings, list)
            else (),
            lint_issue_codes=tuple(sorted(set(lint))) if lint is not None else None,
        )


@dataclass(frozen=True)
class ReplayCase:
    id: str
    operation_type: OperationType
    control: ReplayArm
    treatment: ReplayArm
    warnings_added: tuple[str, ...]
    warnings_removed: tuple[str, ...]
    lint_codes_added: tuple[IssueCode, ...]
    regression_reasons: tuple[str, ...]

    @classmethod
    def compare(
        cls,
        case_id: str,
        operation_type: OperationType,
        control: ReplayArm,
        treatment: ReplayArm,
        voice_margin: float,
    ) -> "ReplayCase":
        reasons = []
        if control.status == "succeeded" and treatment.status != "succeeded":
            reasons.append("status")
        if control.voice_score is not None and treatment.voice_score is not None:
            drop = control.voice_score - treatment.voice_score
            if drop > voice_margin and not isclose(drop, voice_margin, rel_tol=0, abs_tol=1e-12):
                reasons.append("voice_score")
        if control.vision_pass is True and treatment.vision_pass is False:
            reasons.append("vision_pass")
        lint_added = tuple(
            sorted(set(treatment.lint_issue_codes or ()) - set(control.lint_issue_codes or ()))
        )
        if lint_added:
            reasons.append("hard_lint")
        return cls(
            case_id,
            operation_type,
            control,
            treatment,
            tuple(sorted(set(treatment.warnings) - set(control.warnings))),
            tuple(sorted(set(control.warnings) - set(treatment.warnings))),
            lint_added,
            tuple(reasons),
        )


@dataclass(frozen=True)
class ReplayArmSummary:
    statuses: dict[str, int]
    voice_mean: float | None
    voice_count: int
    vision_overall_mean: float | None
    vision_passed: int
    vision_failed: int
    lint_issue_counts: dict[str, int]
    lint_observed_cases: int

    @classmethod
    def from_arms(cls, arms: list[ReplayArm]) -> "ReplayArmSummary":
        voices = [arm.voice_score for arm in arms if arm.voice_score is not None]
        vision = [arm.vision_overall for arm in arms if arm.vision_overall is not None]
        return cls(
            dict(Counter(arm.status for arm in arms)),
            mean(voices) if voices else None,
            len(voices),
            mean(vision) if vision else None,
            sum(arm.vision_pass is True for arm in arms),
            sum(arm.vision_pass is False for arm in arms),
            dict(Counter(code for arm in arms for code in arm.lint_issue_codes or ())),
            sum(arm.lint_issue_codes is not None for arm in arms),
        )


@dataclass(frozen=True)
class ReplayResult:
    set_name: str
    backend: str
    voice_margin: float
    control_sha256: str
    treatment_sha256: str
    cases: tuple[ReplayCase, ...]

    @property
    def control(self) -> ReplayArmSummary:
        return ReplayArmSummary.from_arms([case.control for case in self.cases])

    @property
    def treatment(self) -> ReplayArmSummary:
        return ReplayArmSummary.from_arms([case.treatment for case in self.cases])

    @property
    def regressions(self) -> int:
        return sum(bool(case.regression_reasons) for case in self.cases)

    @property
    def verdict(self) -> Literal["accept", "reject"]:
        return "reject" if self.regressions else "accept"

    @property
    def exit_code(self) -> int:
        return int(self.verdict == "reject")
