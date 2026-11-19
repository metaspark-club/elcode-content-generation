"""Doc 12 C7 / decision #28: deterministic ranking and safe partial results."""

import pytest

from content_gen.agents.c4_lint import CandidateLint, Issue, LintReport
from content_gen.agents.c7_rank import VoiceScore, rank_and_pick
from content_gen.agents.caption_types import CaptionSet


@pytest.mark.parametrize(
    ("row", "expected_rank", "expected_excluded"),
    [
        ("distinct", (("A2", 87.4), ("A1", 77.8), ("A3", 66.2)), {}),
        ("tie", (("A2", 80.0), ("A1", 80.0), ("A3", 66.2)), {}),
        (
            "lint",
            (("A2", 87.4), ("A3", 66.2)),
            {"A1": ("lint:banned_phrase",)},
        ),
        (
            "voice",
            (("A2", 87.4), ("A3", 66.2)),
            {"A1": ("voice:off_brand",)},
        ),
        (
            "audit",
            (("A2", 87.4), ("A3", 66.2)),
            {"A1": ("claim_audit_failed",)},
        ),
        (
            "failed",
            (("A3", 66.2),),
            {
                "A1": ("lint:banned_phrase", "voice:off_brand", "claim_audit_failed"),
                "A2": ("no_score",),
            },
        ),
        ("unknown", (), {}),
        (
            "no_score",
            (("A2", 87.4), ("A3", 66.2)),
            {"A1": ("no_score",)},
        ),
    ],
)
def test_c7_table(
    row: str,
    expected_rank: tuple[tuple[str, float], ...],
    expected_excluded: dict[str, tuple[str, ...]],
) -> None:
    """Protect doc 12 C7 weights, exclusions and sources; decision #28 partial/failure rule."""
    candidates = CaptionSet.from_dict(
        {
            "candidates": [
                {
                    "angle_id": f"A{index}",
                    "title": "A practical invitation",
                    "hook": "Explore a different approach.",
                    "caption": "Explore a different approach. Bring us a problem.",
                    "cta": "Bring us a problem.",
                    "cta_id": "CTA1",
                    "hashtags": [],
                    "claims_used": [{"fact_id": "F-001", "text_span": "different approach"}],
                    "assumptions": [],
                    "language": "en",
                    "char_count": 0,
                }
                for index in range(1, 4)
            ],
            "warnings": [],
            "needs_input": [],
        }
    )
    values = [(82, 4, 3, 5), (81, 5, 4, 5), (78, 2, 4, 4)]
    if row == "tie":
        values[:2] = [(75, 5, 4, 4), (100, 4, 4, 3)]
    scores = []
    for candidate, (overall, audience, hook, originality) in zip(
        candidates.candidates, values, strict=True
    ):
        if (row == "no_score" and candidate.angle_id == "A1") or (
            row == "failed" and candidate.angle_id == "A2"
        ):
            continue
        dimensions: dict[str, dict[str, object]] = {
            name: {"score": 4, "evidence": "Matches the rubric"}
            for name in (
                "tone_dials",
                "personality_traits",
                "vocabulary_and_style",
                "hook_strength",
                "specificity",
                "audience_relevance",
                "single_message",
                "cta_fit",
                "originality_vs_recent",
                "readability_for_platform",
            )
        }
        dimensions["tone_dials"]["off_by"] = {}
        dimensions["audience_relevance"]["score"] = audience
        dimensions["hook_strength"]["score"] = hook
        dimensions["originality_vs_recent"]["score"] = originality
        scores.append(
            VoiceScore.from_dict(
                {
                    "candidate": "A9" if row == "unknown" else candidate.angle_id,
                    "dimensions": dimensions,
                    "overall": overall,
                    "hard_fail": ["off_brand"]
                    if row in ("voice", "failed") and candidate.angle_id == "A1"
                    else [],
                    "fix": [],
                }
            )
        )
    report = LintReport(
        results=tuple(
            CandidateLint(
                candidate.angle_id,
                hard=(Issue("banned_phrase", "Remove banned phrase."),)
                if row in ("lint", "failed") and candidate.angle_id == "A1"
                else (),
                soft=(),
                fixed=candidate,
            )
            for candidate in candidates.candidates
        ),
        passed=row not in ("lint", "failed"),
        revision_instructions=None,
    )
    audits = {
        candidate.angle_id: not (row in ("audit", "failed") and candidate.angle_id == "A1")
        for candidate in candidates.candidates
    }
    if row == "unknown":
        with pytest.raises(ValueError, match="A9"):
            rank_and_pick(candidates, report, scores, audits)
        return

    result = rank_and_pick(candidates, report, scores, audits)
    assert tuple(item.angle_id for item in result.ranked) == tuple(
        angle for angle, _ in expected_rank
    )
    assert tuple(item.composite for item in result.ranked) == pytest.approx(
        tuple(composite for _, composite in expected_rank)
    )
    assert result.excluded == expected_excluded
    assert result.status == ("failed" if row == "failed" else "ok")
    assert result.recommended == (None if row == "failed" else expected_rank[0][0])
    if row == "failed":
        assert result.warnings == (
            "A1: lint:banned_phrase, voice:off_brand, claim_audit_failed",
            "A2: no_score",
        )
    else:
        assert result.warnings == (
            ("only 2 of 3 candidates passed checks",) if len(expected_rank) == 2 else ()
        )
    originals = {candidate.angle_id: candidate for candidate in candidates.candidates}
    for item in result.ranked:
        assert item.candidate == originals[item.angle_id]
        assert item.candidate.claims_used == originals[item.angle_id].claims_used
