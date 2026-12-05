"""C7 deterministic ranking and partial-results policy (doc 12 C7 / decision #28)."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Self

from content_gen.agents.c4_lint import LintReport
from content_gen.agents.caption_types import CaptionCandidate, CaptionSet
from content_gen.contracts.generated.operations.generate_captions_result_schema import (
    VoiceScore as _VoiceScoreBoundary,
)

_RANK_DIMENSIONS = ("audience_relevance", "hook_strength", "originality_vs_recent")


@dataclass(frozen=True)
class VoiceScore:
    candidate: str
    overall: int
    dims: Mapping[str, int]
    hard_fail: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.overall) is not int or not 0 <= self.overall <= 100:
            raise ValueError("Voice overall must be an integer from 0 to 100")
        if not all(name in self.dims for name in _RANK_DIMENSIONS):
            raise ValueError("Voice score must include all three ranking dimensions")
        if any(type(score) is not int or not 1 <= score <= 5 for score in self.dims.values()):
            raise ValueError("Voice dimension scores must be integers from 1 to 5")
        object.__setattr__(self, "dims", MappingProxyType(dict(self.dims)))

    @classmethod
    def from_dict(cls, value: object) -> Self:
        score = _VoiceScoreBoundary.model_validate(value, strict=True)
        dims = score.dimensions
        return cls(
            candidate=score.candidate,
            overall=score.overall,
            dims={
                "tone_dials": dims.tone_dials.score,
                "personality_traits": dims.personality_traits.score,
                "vocabulary_and_style": dims.vocabulary_and_style.score,
                "hook_strength": dims.hook_strength.score,
                "specificity": dims.specificity.score,
                "audience_relevance": dims.audience_relevance.score,
                "single_message": dims.single_message.score,
                "cta_fit": dims.cta_fit.score,
                "originality_vs_recent": dims.originality_vs_recent.score,
                "readability_for_platform": dims.readability_for_platform.score,
            },
            hard_fail=tuple(reason.root for reason in score.hard_fail),
        )


@dataclass(frozen=True)
class RankedCandidate:
    angle_id: str
    composite: float
    candidate: CaptionCandidate


@dataclass(frozen=True)
class RankResult:
    ranked: tuple[RankedCandidate, ...]
    recommended: str | None
    excluded: Mapping[str, tuple[str, ...]]
    warnings: tuple[str, ...]
    status: Literal["ok", "failed"]


def rank_and_pick(
    candidates: CaptionSet,
    lint: LintReport,
    scores: Sequence[VoiceScore],
    audits_passed: Mapping[str, bool],
    *,
    citation_mismatches: Collection[str] = (),
) -> RankResult:
    """Return all survivors; only a successful batch receives a recommendation.

    Exclusion reasons are ordered lint codes, voice failures, claim audit,
    citation mismatch, then missing score. Missing lint/audit entries are invalid input.
    """
    angles = {candidate.angle_id for candidate in candidates.candidates}
    by_score: dict[str, VoiceScore] = {}
    for voice_score in scores:
        if voice_score.candidate not in angles:
            raise ValueError(f"Score for unknown angle_id: {voice_score.candidate}")
        if voice_score.candidate in by_score:
            raise ValueError(f"Duplicate score for angle_id: {voice_score.candidate}")
        by_score[voice_score.candidate] = voice_score
    by_lint = {result.angle_id: result for result in lint.results}
    if not angles <= by_lint.keys() or not angles <= audits_passed.keys():
        raise ValueError("Every candidate requires a lint result and claim audit")

    ranked: list[RankedCandidate] = []
    excluded: dict[str, tuple[str, ...]] = {}
    for candidate in candidates.candidates:
        angle = candidate.angle_id
        score = by_score.get(angle)
        reasons = [f"lint:{issue.code}" for issue in by_lint[angle].hard]
        if score is not None:
            reasons.extend(f"voice:{reason}" for reason in score.hard_fail)
        if audits_passed[angle] is not True:
            reasons.append("claim_audit_failed")
        elif angle in citation_mismatches:
            reasons.append("citation_mismatch")
        if score is None:
            reasons.append("no_score")
        if reasons:
            excluded[angle] = tuple(reasons)
            continue
        # The missing-score exclusion above guarantees a validated score here.
        if score is None:
            raise ValueError(f"Cannot rank {angle} without a voice score")
        composite = round(
            0.40 * score.overall
            + sum(0.20 * (score.dims[name] - 1) / 4 * 100 for name in _RANK_DIMENSIONS),
            2,
        )
        ranked.append(RankedCandidate(angle, composite, candidate))

    # Python's stable sort preserves original candidate order for complete ties.
    ranked.sort(key=lambda item: (-item.composite, -by_score[item.angle_id].overall))
    failed = len(ranked) < 2
    warnings: tuple[str, ...] = ()
    if failed:
        warnings = tuple(f"{angle}: {', '.join(reasons)}" for angle, reasons in excluded.items())
    elif len(ranked) == 2:
        warnings = (
            "only 2 of 3 candidates passed checks",
            *(
                f"{angle}: citation_mismatch"
                for angle, reasons in excluded.items()
                if "citation_mismatch" in reasons
            ),
        )
    return RankResult(
        ranked=tuple(ranked),
        recommended=None if failed else ranked[0].angle_id,
        excluded=MappingProxyType(excluded),
        warnings=warnings,
        status="failed" if failed else "ok",
    )
