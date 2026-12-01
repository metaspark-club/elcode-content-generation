"""Visual evals distinguish seed checks from independently reviewed output (#87)."""

from dataclasses import replace

import pytest
from pydantic import JsonValue

from content_gen.evals.scorers import (
    CaseResult,
    FinalBackgroundReview,
    final_generated_background,
    score,
)
from content_gen.evals.sets import FIXTURES, JSON_OBJECT, EvalCase
from content_gen.pipelines.visuals.design import asset_id, generated_prefix
from content_gen.ports.model import ImageInput


@pytest.fixture
def visual_case() -> EvalCase:
    return EvalCase.model_validate(
        {
            "id": "poster",
            "operation_type": "content.generate_visual_draft",
            "request_fixture": "generate_visual_draft/happy_path",
            "expect": {"state": "succeeded"},
        }
    )


def test_delivered_background_matches_contract_fixture(visual_case: EvalCase) -> None:
    """Use the real receipt and design nesting shared by the operation and eval runner."""
    fixture = FIXTURES / "generate_visual_draft" / "happy_path.result.json"
    result = CaseResult("succeeded", JSON_OBJECT.validate_json(fixture.read_bytes()), 0)
    final = final_generated_background(visual_case, result)
    assert final is not None
    assert final.s3_key.endswith("/final/seed_41_upscaled.png")


@pytest.mark.parametrize(
    ("scenario", "observed"),
    [
        ("labelled-clean", 0),
        ("labelled-text", 1),
        ("unreviewed", None),
        ("wrong-asset", None),
        ("seed-as-layer", None),
        ("fallback", None),
    ],
)
def test_baked_text_review(visual_case: EvalCase, scenario: str, observed: int | None) -> None:
    """A V3-rejected seed never becomes evidence about the delivered asset's pixels."""
    brand, operation = "brand", "operation"
    prefix = generated_prefix(brand, operation)
    seed_key, final_key = f"{prefix}/bg0/seed.png", f"{prefix}/final/background.png"
    seed, final = asset_id(seed_key), asset_id(final_key)
    selected = seed if scenario == "seed-as-layer" else final
    result = CaseResult(
        "succeeded",
        {
            "brand_id": brand,
            "operation_id": operation,
            "output": {
                "design_document": {
                    "layers": [
                        {"role": "background", "type": "image", "props": {"asset_id": selected}}
                    ]
                },
                "background_fallback_used": scenario == "fallback",
                "generated_assets": [
                    {"asset_id": seed, "s3_key": seed_key},
                    {"asset_id": final, "s3_key": final_key},
                ],
                "vision_scores": [
                    {"asset_id": seed, "score": {"checks": {"baked_text": {"found": True}}}}
                ],
            },
        },
        0,
    )
    if scenario in {"seed-as-layer", "fallback"}:
        assert final_generated_background(visual_case, result) is None
    else:
        assert final_generated_background(visual_case, result) == ImageInput(final, final_key)
    if scenario != "unreviewed":
        result = replace(
            result,
            final_background_review=FinalBackgroundReview(
                seed if scenario == "wrong-asset" else selected, scenario == "labelled-text"
            ),
        )
    rows = {row.metric: row for row in score(visual_case, result)}
    assert (rows["baked_text_seed_rate"].value, rows["baked_text_seed_rate"].n) == (1, 1)
    if observed is None:
        assert "baked_text_final_rate" not in rows
    else:
        row = rows["baked_text_final_rate"]
        assert (row.value, row.n) == (observed, 1)
        assert final in row.note


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We assemble", True),
        ("We assemble 99 teams", False),
        ("We assemble teams for free", False),
        (None, False),
    ],
)
def test_poster_meaning_uses_production_checks(
    visual_case: EvalCase, text: str | None, expected: bool
) -> None:
    """Grounding follows normalized whitespace and still tests the displayed text."""
    headline: JsonValue = (
        {
            "text": text,
            "source_span": "Need different skills for one project? We assemble",
            "meaning_risk": "low",
        }
        if text is not None
        else None
    )
    result = CaseResult(
        "succeeded", {"output": {"poster_copy": {"slots": {"headline": headline}}}}, 0
    )
    rows = {row.metric: row for row in score(visual_case, result)}
    assert rows["poster_meaning_preserved"].passed is expected
