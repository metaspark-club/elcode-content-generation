"""Focused decision #16 / doc 12 V0 table: extractive copy, fit and review flags."""

from dataclasses import dataclass

import pytest

from content_gen.contracts.generated.internal.v0_poster_copy_output_schema import (
    V0PosterCopyPlannerModelOutput,
)
from content_gen.pipelines.visuals.templates import default_catalogue
from content_gen.prompts.blocks.core import mapping


def draft(
    headline: str | None,
    *,
    source: str | None = None,
    subhead: str | None = None,
    modified: bool = False,
    risk: str = "none",
) -> V0PosterCopyPlannerModelOutput:
    def slot(text: str, span: str) -> dict[str, object]:
        return {"text": text, "source_span": span, "modified": modified, "meaning_risk": risk}

    return V0PosterCopyPlannerModelOutput.model_validate(
        {
            "slots": {
                "headline": slot(headline, source or headline) if headline is not None else None,
                "subhead": slot(subhead, subhead) if subhead is not None else None,
                "tag": None,
                "cta": None,
            },
            "meaning_risk": "none",
            "total_words": 99,
            "notes": "Extract from approved caption.",
        }
    )


@dataclass(frozen=True)
class Check:
    name: str
    headline: str | None = "A team"
    caption: str = "A team"
    source: str | None = None
    subhead: str | None = None
    cap: int = 12
    valid: bool = False


@pytest.mark.parametrize(
    "row",
    [
        Check("1-absent-role", subhead="team"),
        Check("2-required-null", headline=None),
        Check("3-char-limit", "word " * 14 + "one", "word " * 14 + "one", cap=40),
        Check("4-explicit-lines", "One\ntwo\nthree\nfour", "One two three four"),
        Check("5-case-sensitive-span", source="a team"),
        Check("6-new-number-token", "12%", "12 teams", source="12"),
        Check("150-new-price-on-known-number", "450 USD", "450 customers", source="450"),
        # #159: an approved seat count cannot become a hyphenated price in V0.
        Check(
            "159-hyphenated-price",
            "450-dollar course",
            "Our dollar budgeting course has 450 seats,",
            source="450",
        ),
        Check("7-new-offer-term", "EXCLUSIVE", source="team"),
        Check("8-word-cap", cap=1),
        Check(
            "valid-exact-max-chars", "word " * 14 + "go", "word " * 14 + "go", cap=40, valid=True
        ),
        Check(
            "valid-exact-max-lines",
            "Build with us\nMeet our team\nPlan your work",
            "Build with us. Meet our team. Plan your work.",
            source="Build with us",
            valid=True,
        ),
    ],
    ids=lambda row: row.name,
)
def test_slot_errors(row: Check) -> None:
    """Doc 12 V0 / #70: each forbidden edit fails alone; exact fit limits are inclusive."""
    from content_gen.agents.v0_checks import slot_errors

    out = draft(row.headline, source=row.source, subhead=row.subhead)
    template = default_catalogue().get(
        "template_cutout_hero_v1" if row.name == "1-absent-role" else "template_headline_band_v1"
    )
    errors = slot_errors(out, row.caption, template, row.cap)
    assert (errors == []) == row.valid, errors


@pytest.mark.parametrize(
    ("text", "model_modified", "model_risk", "novel", "modified", "risk", "review"),
    [
        ("A  TEAM", False, "none", [], False, "none", False),
        ("The NiMbLe, team", False, "none", ["nimble"], True, "low", True),
        ("A team", True, "medium", [], True, "medium", True),
    ],
    ids=["normalized-verbatim", "novel-content-risk-floor", "preserve-higher-model-risk"],
)
def test_finalize_risk(
    text: str,
    model_modified: bool,
    model_risk: str,
    novel: list[str],
    modified: bool,
    risk: str,
    review: bool,
) -> None:
    """Decision #16 / doc 12 V0: only modified, nonzero-risk layers require review."""
    from content_gen.agents.v0_checks import finalize, novel_words

    caption = "A team works together."
    out = draft(text, source="A team", modified=model_modified, risk=model_risk)
    assert novel_words(text, caption) == novel
    output = finalize(out, caption)
    headline = mapping(mapping(output["slots"])["headline"])
    assert (headline["modified"], headline["meaning_risk"], headline["review_required"]) == (
        modified,
        risk,
        review,
    )
    assert output["meaning_risk"] == risk
    assert output["notes"] == "Extract from approved caption."
