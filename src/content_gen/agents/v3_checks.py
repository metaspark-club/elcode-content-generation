"""Doc 12 V3: enforce code evidence, contract pass conditions, and stable seed ranking."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

from content_gen.agents.v1_checks import BrandVisual
from content_gen.contracts.generated.operations.generate_visual_draft_result_schema import (
    Issue,
    RetryAdvice,
    V3VisionScore,
    Where,
)
from content_gen.pipelines.visuals.signals import (
    BAKED_TEXT_MIN_CHARS,
    CALM_BUSYNESS_MAX,
    CodeSignals,
)

if TYPE_CHECKING:
    from content_gen.agents.v3_vision_critic import SeedVerdict

_GENERIC = "Keep the composition simpler with one calm subject and open plain areas."


def palette_band(distance: float) -> int:
    return 5 - bisect_left((10, 20, 30, 45, 60), distance)


def _ocr_location(signals: CodeSignals) -> str | None:
    if signals.ocr_chars_found >= BAKED_TEXT_MIN_CHARS:
        return f"OCR found {signals.ocr_chars_found} characters"
    return None


def _busy(signals: CodeSignals) -> list[tuple[str, float]]:
    return [(label, n) for label, n in signals.region_busyness if n > CALM_BUSYNESS_MAX]


def _issues(signals: CodeSignals) -> list[str]:
    return [f"{label} busyness {n:.2f}" for label, n in _busy(signals)]


def advice_from_signals(signals: CodeSignals, brand: BrandVisual | None = None) -> str:
    parts = []
    if _ocr_location(signals):
        parts.append(
            "Use only plain shapes and surfaces; every area carries pure texture and colour."
        )
    if busy := _busy(signals):
        labels = ", ".join(label for label, _ in busy)
        colour = brand.colours[0][0] if brand and brand.colours else "a single colour"
        parts.append(f"Keep {labels} a plain, low-detail field in {colour}.")
    return " ".join(" ".join(parts).split()[:40]) or _GENERIC


def code_score(signals: CodeSignals, brand: BrandVisual | None = None) -> dict[str, object]:
    where = _ocr_location(signals)
    issues = _issues(signals)
    return {
        "checks": {
            "baked_text": {"found": where is not None, "where": where},
            "calm_regions_clear": {"clear": not issues, "issues": issues},
            "palette_adherence": palette_band(signals.palette_distance),
            "mood_match": 0,
            "clutter": 5,
            "artifacts": {"found": False, "where": None},
            "forbidden_motif": {"found": False, "which": None},
            "subject_clash": {"found": False},
        },
        "overall": 0,
        "pass": False,
        "retry_advice": advice_from_signals(signals, brand),
    }


def passing_score(score: V3VisionScore) -> bool:
    checks = score.checks
    return (
        score.pass_
        and not checks.baked_text.found
        and checks.calm_regions_clear.clear
        and not checks.forbidden_motif.found
        and score.overall >= 70
    )


def apply_auto_fails(
    score: Mapping[str, object], signals: CodeSignals, brand: BrandVisual
) -> dict[str, object]:
    # Parse a fresh typed object; the raw judgement is never overwritten.
    out = V3VisionScore.model_validate(score)
    checks = out.checks
    if where := _ocr_location(signals):
        checks.baked_text.found = True
        if checks.baked_text.where is None:
            checks.baked_text.where = Where(root=where)
    if issues := _issues(signals):
        checks.calm_regions_clear.clear = False
        checks.calm_regions_clear.issues.extend(Issue(root=i) for i in issues)
    out.pass_ = passing_score(out)
    if out.pass_:
        out.retry_advice = None
    elif out.retry_advice is None:
        out.retry_advice = RetryAdvice(root=advice_from_signals(signals, brand))
    return out.model_dump(by_alias=True)


def rank_passing(verdicts: Sequence[SeedVerdict]) -> list[SeedVerdict]:
    return sorted(
        (v for v in verdicts if v.score["pass"] is True),
        key=lambda v: (
            cast(int, v.score["overall"]),
            -v.signals.max_busyness,
            -v.signals.palette_distance,
        ),
        reverse=True,
    )


def pick_best(verdicts: Sequence[SeedVerdict]) -> SeedVerdict | None:
    ranked = rank_passing(verdicts)
    return ranked[0] if ranked else None
