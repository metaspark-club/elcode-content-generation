"""#78: regenerate a single layer through the HTTP operation without discarding edits."""

import json
from dataclasses import dataclass
from typing import cast

import pytest

from content_gen.adapters.fakes import FakeLLM, FakeVisionLLM
from content_gen.pipelines.visuals.composer import ComposeInput, GeneratedBackground, compose
from content_gen.pipelines.visuals.templates import default_catalogue
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.registry import PromptRegistry

from .caption_scripts import FIXTURES, load_snapshot, pin_snapshot
from .caption_scripts import registries as shared_registries
from .visual_scripts import (
    CUTOUT_TEMPLATE,
    HEADLINE,
    LOGO,
    NOPE,
    TEMPLATE,
    TONE,
    V1,
    V3,
    VisualHarness,
    VisualWorker,
    assert_error,
    assert_generated_assets,
    assert_generated_background,
    direction_reply,
    fixture_request,
    passing_scores,
)

registries = shared_registries
CONSTRAINT = "Make the background warmer."
OLD_ASSET = "asset_elcode_bg_original"
SPLIT_TEMPLATE = "template_split_block_v1"


@dataclass(frozen=True)
class Row:
    name: str
    user_edit: bool = False
    fail: bool = False
    template: str = TEMPLATE
    foreign_asset: str | None = None
    consent_revoked: bool = False


ROWS = (
    Row("happy"),  # #147: replace the shared fixture's background without changing other layers.
    Row("user-edits-kept", user_edit=True),  # #78 / doc 12 QA: never fix a user layer.
    Row("split-layout-kept", template=SPLIT_TEMPLATE),  # P4.1: preserve photo slot and decorations.
    Row("failure-keeps-background", fail=True),  # #78 / #31: preserve the entire document.
    # #95: a new mask from the pinned draft can be kept until the photo loses consent.
    Row("cutout-kept-on-regenerate", template=CUTOUT_TEMPLATE),
    Row("cutout-removed-on-regenerate", template=CUTOUT_TEMPLATE, consent_revoked=True),
    Row("unknown-template", template=NOPE),  # #78 / #69: reject unknown design templates.
    # #160: scope secondary references even when the primary photo is approved.
    Row("foreign-photo-mask", foreign_asset="mask"),
    Row("foreign-text-font", foreign_asset="font"),
)


def _compose_input(template_id: str = TEMPLATE) -> dict[str, object]:
    return compose(
        ComposeInput(
            post_id="post_elcode_demo",
            version=3,
            template=default_catalogue().get(template_id),
            poster_copy={"slots": {"headline": {"text": HEADLINE}, "cta": {"text": "Tell us"}}},
            art_direction={
                "template_id": template_id,
                "background": {"palette": [TONE]},
                "scrim": {"needed": False},
            },
            assets={"logo_choice": LOGO, "ranked": []},
            background=GeneratedBackground(OLD_ASSET, "old-model", 41, f"{V1}@1.0.0"),
            language="en",
        ),
        load_snapshot("elcode_full"),
    ).document


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.name)
def test_regenerate_background(row: Row, registries: tuple[PromptRegistry, ModelRegistry]) -> None:
    """#78: check the replacement, immutable user edits, and failure at the HTTP boundary."""
    request = fixture_request("regenerate_background")
    data = cast(dict[str, object], request["input"])
    if row.name != "happy":
        document = _compose_input(SPLIT_TEMPLATE if row.template == SPLIT_TEMPLATE else TEMPLATE)
        layers = cast(list[dict[str, object]], document["layers"])
        brand_snapshot = load_snapshot("elcode_full")
        if row.user_edit:
            headline = next(layer for layer in layers if layer["role"] == "headline")
            headline["last_changed_by"] = "user"
            cast(dict[str, object], headline["props"]).update(colour="#F26A1B", font_size=70)
        if row.template == CUTOUT_TEMPLATE:
            fixture = fixture_request("generate_visual_draft", "cutout")
            brand_snapshot = dict(mapping(mapping(fixture["input"])["snapshot"]))
            prior = json.loads((FIXTURES / "generate_visual_draft/cutout.result.json").read_bytes())
            document = cast(dict[str, object], prior["output"]["design_document"])
            layers = cast(list[dict[str, object]], document["layers"])
            if row.consent_revoked:
                revoked_photo = cast(
                    dict[str, object],
                    records(mapping(brand_snapshot["retrieval_candidates"])["photos"])[0],
                )
                revoked_photo["flags"] = ["consent_needed"]
                # Even an explicitly linked mask must be dropped when the photo is rejected.
                revoked_photo["mask_asset_id"] = mapping(layers[1]["props"])["mask_asset_id"]
        if row.foreign_asset == "mask":
            photo = records(mapping(brand_snapshot["retrieval_candidates"])["photos"])[0]
            logo = next(layer for layer in layers if layer["role"] == "logo")
            layers.append(
                {
                    **logo,
                    "id": "layer_photo",
                    "role": "photo",
                    "props": {
                        **mapping(logo["props"]),
                        "asset_id": photo["asset_id"],
                        "mask_asset_id": "asset_bloom_photo_mask",
                    },
                }
            )
        if row.foreign_asset == "font":
            headline = next(layer for layer in layers if layer["role"] == "headline")
            cast(dict[str, object], headline["props"])["font_asset_id"] = "asset_bloom_font"
        cast(dict[str, object], document["canvas"])["template"] = row.template
        data.update(design_document=document, constraint_text=CONSTRAINT)
        pins = cast(list[dict[str, object]], request["depends_on"])
        next(pin for pin in pins if pin["record_type"] == "design_revision")["revision"] = document[
            "version"
        ]
        pin_snapshot(request, brand_snapshot)
    original = mapping(data["design_document"])
    original_layers = records(original["layers"])

    snapshot = mapping(data["snapshot"])
    model = FakeLLM({V1: [direction_reply(row.template, snapshot)]} if row.template != NOPE else {})
    vision = FakeVisionLLM({V3: passing_scores()} if not row.fail and row.template != NOPE else {})
    worker = VisualWorker(fail=row.fail)
    result = VisualHarness(model, vision, worker).submit(request, registries)
    if row.template == NOPE or row.foreign_asset:
        assert_error(result, "invalid_request")
        return

    assert "output" in result, result
    output = mapping(result["output"])
    updated = mapping(output["design_document"])
    assert output["background_fallback_used"] is row.fail
    if row.fail:
        assert json.dumps(updated, sort_keys=True) == json.dumps(original, sort_keys=True)
        assert output["generated_assets"] == []
        assert "A new background could not be generated; the current background was kept." in cast(
            list[str], output["warnings"]
        )
        return

    after = records(updated["layers"])
    assert updated["version"] == original["version"]
    expected_layers = [
        layer
        for layer in original_layers
        if not (row.consent_revoked and layer["role"] == "cutout")
    ]
    assert [layer["id"] for layer in after] == [layer["id"] for layer in expected_layers]
    assert (
        mapping(after[0]["props"])["asset_id"] != mapping(original_layers[0]["props"])["asset_id"]
    )
    assets = records(output["generated_assets"])
    assert len(assets) == 4
    assert_generated_assets(assets, worker)
    assert_generated_background(assets[2], after[0], worker)
    assert json.dumps(after[1:], sort_keys=True) == json.dumps(expected_layers[1:], sort_keys=True)
    if row.template == SPLIT_TEMPLATE:
        slot = default_catalogue().get(SPLIT_TEMPLATE).photo_slot
        assert slot is not None
        assert after[0]["bbox"] == original_layers[0]["bbox"] == slot.bbox.model_dump()
        assert mapping(after[0]["props"])["fit"] == slot.fit
        assert any(layer["role"] == "decoration" for layer in after[1:])
    direction = next(call for call in model.calls if call.call.prompt_ref.startswith(f"{V1}@"))
    user = next(msg.content for msg in direction.messages if msg.role == "user")
    assert str(data["constraint_text"]) in user
    if row.consent_revoked:
        assert "cutout_removed:Consent is not recorded." in cast(list[str], output["warnings"])
        assert "<existing_cutout>" not in user
    elif row.template == CUTOUT_TEMPLATE:
        assert "<existing_cutout>" in user
        assert str(mapping(original_layers[1]["props"])["alt"]) in user
