"""#78: exercise V0-V4 through the visual draft HTTP operation with fake ports."""

import json
from dataclasses import dataclass
from typing import Literal, cast

import pytest

from content_gen.adapters.fakes import ApproxFontMetrics, FakeLLM, FakeVisionLLM, Reply
from content_gen.pipelines.visuals.qa import check_design
from content_gen.pipelines.visuals.templates import default_catalogue
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.registry import PromptRegistry

from .caption_scripts import BLOOM, load_snapshot, pin_snapshot
from .caption_scripts import registries as shared_registries
from .visual_scripts import (
    BLOOM_HEADLINE,
    BLOOM_LOGO,
    HEADLINE,
    LOGO,
    NOPE,
    PHOTO,
    PHOTO_TEMPLATE,
    TEMPLATE,
    TONE,
    V0,
    V1,
    V2,
    V3,
    V4,
    VisualHarness,
    VisualWorker,
    assert_error,
    assert_generated_assets,
    assert_generated_background,
    assets_reply,
    direction_reply,
    fixture_request,
    passing_scores,
    poster_reply,
)

registries = shared_registries


@dataclass(frozen=True)
class Row:
    name: str
    mode: Literal["generate", "asset", "solid"] = "generate"
    template: str = TEMPLATE
    reject_rounds: tuple[int, ...] = ()
    hero: str | None = None
    fail: bool = False
    cancel: bool = False
    bloom: bool = False
    fallback_warning: str | None = None
    score_count: int = 0
    asset_count: int = 0


ROWS = (
    Row("happy-generate", score_count=2, asset_count=3),  # #147: run the shared fixture as-is.
    Row(  # #78 / #31, #142: use V3 advice for exactly one retry.
        "baked-text-retry", reject_rounds=(0,), score_count=4, asset_count=5
    ),
    Row(  # #147 / #31, #142: preserve scored seeds when falling back to a brand token.
        "critic-gives-up",
        reject_rounds=(0, 1),
        fallback_warning="The background could not be generated; a brand colour was used instead.",
        score_count=4,
        asset_count=4,
    ),
    Row(  # #78 / #31: an eligible brand photo takes precedence over the solid.
        "critic-gives-up-photo",
        reject_rounds=(0, 1),
        hero=PHOTO,
        fallback_warning="The background could not be generated; a brand photo was used instead.",
        score_count=4,
        asset_count=4,
    ),
    Row(  # #78 / #31: an image worker failure goes straight to fallback, not a retry.
        "image-failure",
        fail=True,
        fallback_warning="The background could not be generated; a brand colour was used instead.",
    ),
    Row("photo-mode", mode="asset", template=PHOTO_TEMPLATE, hero=PHOTO),  # #78 / #31: V2 photo.
    Row("solid-mode", mode="solid"),  # #78 / #27, #31: intentional solid, no fallback.
    Row("cancel-mid-image", cancel=True),  # #78 / #73: stop the in-flight worker job.
    Row("bad-template", template=NOPE),  # #78 / #69: reject unknown IDs before running models.
    Row("second-brand", bloom=True, score_count=2, asset_count=3),  # #78 / AGENTS rule 4.
)


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.name)
def test_generate_visual_draft(row: Row, registries: tuple[PromptRegistry, ModelRegistry]) -> None:
    """#78: test the actual operation result and visible side effects at fake ports."""
    request = fixture_request("generate_visual_draft")
    data = cast(dict[str, object], request["input"])
    caption = cast(dict[str, object], data["approved_caption"])
    brief = cast(dict[str, object], data["brief"])
    snapshot = mapping(data["snapshot"])
    headline, logo = HEADLINE, LOGO
    if row.name != "happy-generate":
        data.update(
            template_preference=NOPE if row.template == NOPE else None,
            background_mode=row.mode,
            selected_asset_ids=[row.hero] if row.hero else [],
        )
        snapshot = load_snapshot("bloom_bakery_full" if row.bloom else "elcode_full")
        pin_snapshot(request, snapshot)
        brief.update(
            pillar_id="pillar_elcode_p3",
            segment_id="seg_elcode_a",
            objective_id="obj_elcode_o1",
            cta_id="cta_elcode_cta4",
            message_id="msg_elcode_m1",
        )
    if row.bloom:
        headline, logo = BLOOM_HEADLINE, BLOOM_LOGO
        caption.update(
            post_id="post_bloom_rye",
            caption=headline,
            claims_used=[{"fact_id": "fact_bloom_007", "text_span": headline}],
        )
        brief.update(
            BLOOM.selection,
            message_id="msg_bloom_m1",
            central_message=headline,
            pillar_reason="The brief is about bread for the table.",
            avoid_repeating=[],
        )
        for angle in cast(list[dict[str, object]], brief["angles"]):
            angle["allowed_fact_ids"] = ["fact_bloom_007"] if angle["id"] == "A1" else []

    model = FakeLLM(
        {}
        if row.template == NOPE
        else {
            V0: [poster_reply(headline)],
            V1: [direction_reply(row.template, snapshot, bloom=row.bloom)]
            * (2 if row.reject_rounds else 1),
            V2: [assets_reply(snapshot, logo, row.hero)],
        }
    )
    vision_script: dict[str, list[Reply]] = {}
    if row.asset_count > row.score_count:
        vision_script[V3] = passing_scores()
    if row.template != NOPE and not row.cancel:
        description = "Folded linen" if row.bloom else "Folded paper modules"
        vision_script[V4] = [Reply.json({"alt_text": f'{description} with the text "{headline}"'})]
    vision = FakeVisionLLM(vision_script)
    worker = VisualWorker(reject_rounds=row.reject_rounds, fail=row.fail)
    result = VisualHarness(model, vision, worker).submit(
        request,
        registries,
        cancel=row.cancel,
        expected_progress=("alt_text_writer", 100) if row.name == "happy-generate" else None,
    )

    if row.cancel:
        assert_error(result, "cancelled", status="cancelled")
        assert worker.cancelled
        return
    if row.template == NOPE:
        assert_error(result, "invalid_request")
        assert not model.calls
        assert not vision.calls
        return

    output = mapping(result["output"])
    document = mapping(output["design_document"])
    layers = records(document["layers"])
    first = layers[0]
    assert first["role"] == "background"
    assert mapping(document["canvas"])["template"] == row.template
    assert output["background_fallback_used"] is (row.fallback_warning is not None)
    assert headline in str(output["alt_text"])

    scores = records(output["vision_scores"])
    assets = records(output["generated_assets"])
    assert len(scores) == row.score_count
    assert len(assets) == row.asset_count
    assert [entry["asset_id"] for entry in scores] == [a["asset_id"] for a in assets[: len(scores)]]
    assert mapping(result["provenance"])["seeds"] == list(dict.fromkeys(a["seed"] for a in assets))
    assert_generated_assets(assets, worker)
    if row.asset_count > row.score_count:
        assert_generated_background(assets[-1], first, worker)
    elif row.hero:
        assert first["type"] == "image"
        assert mapping(first["props"])["asset_id"] == row.hero
    else:
        assert first["type"] == "shape"
        assert mapping(first["props"])["fill"] == TONE
    if row.fallback_warning:
        assert row.fallback_warning in cast(list[str], output["warnings"])
    if row.mode != "generate":
        assert not worker.requests
    if row.name in {"baked-text-retry", "image-failure"}:
        v1_calls = [call for call in model.calls if call.call.prompt_ref.startswith(f"{V1}@")]
        if row.fail:
            assert len(v1_calls) == 1
            assert not any(call.call.prompt_ref.startswith(f"{V3}@") for call in vision.calls)
        else:
            assert len(v1_calls) == 2
            first_score = mapping(scores[0]["score"])
            assert first_score["pass"] is False
            advice = first_score["retry_advice"]
            assert isinstance(advice, str)
            assert advice
            user = next(msg.content for msg in v1_calls[1].messages if msg.role == "user")
            assert advice in user
            assert all(mapping(entry["score"])["pass"] is True for entry in scores[2:])

    nodes = records(mapping(result["provenance"])["calls"])
    prompts = {str(node["prompt"]).partition("@")[0] for node in nodes}
    if row.name == "photo-mode":
        assert V2 in prompts
    if row.name == "happy-generate":
        assert {V0, V1, V3, V4} <= prompts
        assert any(node["node"] == "image" for node in nodes)
        assert (
            next(mapping(layer["props"])["text"] for layer in layers if layer["role"] == "headline")
            == headline
        )
        assert check_design(
            document,
            default_catalogue().get(row.template),
            snapshot,
            metrics=ApproxFontMetrics(),
            image_tones={str(first["id"]): TONE},
        ).passed
    if row.bloom:
        assert result["brand_id"] == snapshot["brand_id"]
        assert str(load_snapshot("elcode_full")["brand_id"]) not in json.dumps(result)
        assert "elcode" not in json.dumps(output).casefold()
        assert (
            mapping(next(layer for layer in layers if layer["role"] == "logo")["props"])["asset_id"]
            == BLOOM_LOGO
        )
