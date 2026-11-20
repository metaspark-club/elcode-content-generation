"""Doc 12 V3 / #74: deterministic rejection and tie-breaking outside the VLM."""

import re
from copy import deepcopy

import pytest

from content_gen.agents.v1_checks import brand_visual
from content_gen.prompts.blocks.core import mapping
from tests.unit.agents.test_v1_art_director import elcode_snapshot
from tests.unit.agents.test_v3_vision_critic import SCORE_SCHEMA, score


@pytest.mark.parametrize(
    ("distance", "band"),
    [
        (10, 5),
        (10.01, 4),
        (20, 4),
        (20.01, 3),
        (30, 3),
        (30.01, 2),
        (45, 2),
        (45.01, 1),
        (60, 1),
        (60.01, 0),
    ],
)
def test_palette_band(distance: float, band: int) -> None:
    """#32 / #74: the upper distance boundary belongs to the closer palette band."""
    from content_gen.agents.v3_checks import palette_band

    assert palette_band(distance) == band


def test_code_score() -> None:
    """Doc 12 V3 / #74: a rejected seed has a complete score with localized code evidence."""
    from content_gen.agents.v3_checks import code_score
    from content_gen.pipelines.visuals.signals import CodeSignals

    signals = CodeSignals(3, 30, (("calm 1", 0.21), ("headline", 0.08)))
    result = code_score(signals)
    SCORE_SCHEMA.validate(result)
    assert result["overall"] == 0
    assert result["pass"] is False
    assert result["retry_advice"]
    assert result["checks"] == {
        "baked_text": {"found": True, "where": "OCR found 3 characters"},
        "calm_regions_clear": {"clear": False, "issues": ["calm 1 busyness 0.21"]},
        "palette_adherence": 3,
        "clutter": 5,
        "mood_match": 0,
        "artifacts": {"found": False, "where": None},
        "subject_clash": {"found": False},
        "forbidden_motif": {"found": False, "which": None},
    }


@pytest.mark.parametrize("case", ["ocr", "busy", "motif", "low-overall", "clean-pass"])
def test_apply_auto_fails(case: str) -> None:
    """Doc 12 V3 / #74: override model optimism without mutating its raw judgement."""
    from content_gen.agents.v3_checks import apply_auto_fails
    from content_gen.pipelines.visuals.signals import CodeSignals

    clean = case == "clean-pass"
    raw = score(
        69 if case == "low-overall" else 70,
        motif=case == "motif",
        advice="Keep the field plain." if clean else None,
    )
    original = deepcopy(raw)
    signals = CodeSignals(
        3 if case == "ocr" else 2, 4, (("headline", 0.22 if case == "busy" else 0.08),)
    )
    result = apply_auto_fails(raw, signals, brand_visual(elcode_snapshot()))
    SCORE_SCHEMA.validate(result)
    assert raw == original
    assert result["pass"] is clean
    checks = mapping(result["checks"])
    if clean:
        assert result["retry_advice"] is None
    else:
        assert result["retry_advice"]
    if case == "ocr":
        assert checks["baked_text"] == {"found": True, "where": "OCR found 3 characters"}
    elif case == "busy":
        assert checks["calm_regions_clear"] == {
            "clear": False,
            "issues": ["headline busyness 0.22"],
        }
    elif case == "motif":
        assert mapping(checks["forbidden_motif"])["found"] is True


def test_pick_best() -> None:
    """Doc 12 V3 / #74: passed first, then overall, least busy, nearest palette, input order."""
    from content_gen.agents.v3_checks import pick_best
    from content_gen.agents.v3_vision_critic import SeedVerdict
    from content_gen.pipelines.visuals.signals import CodeSignals

    # Each successive challenger wins on the next criterion, except the exact tie.
    rows = [
        (1, False, 99, 0.0, 0.0),
        (2, True, 78, 0.0, 0.0),
        (3, True, 81, 0.06, 1.0),
        (4, True, 81, 0.02, 8.0),
        (42, True, 81, 0.02, 3.0),
        (5, True, 81, 0.02, 3.0),
    ]
    verdicts = [
        SeedVerdict(
            seed,
            f"{seed}.png",
            CodeSignals(0, distance, (("calm 1", busy),)),
            score(overall, passed=passed),
            "vlm",
        )
        for seed, passed, overall, busy, distance in rows
    ]
    assert pick_best(verdicts) == verdicts[4]


def test_retry_advice() -> None:
    """Doc 12 V3 / #74: even many busy regions yield concise, positive V1 constraints."""
    from content_gen.agents.v3_checks import advice_from_signals
    from content_gen.pipelines.visuals.signals import CodeSignals

    signals = CodeSignals(8, 0, tuple((f"calm {i}", 0.2) for i in range(1, 30)))
    advice = advice_from_signals(signals)
    assert "plain shapes and surfaces" in advice
    assert "calm 1" in advice
    assert len(advice.split()) <= 40
    assert not re.search(r"\b(no|not|never|without|avoid|don't)\b", advice, re.I)
