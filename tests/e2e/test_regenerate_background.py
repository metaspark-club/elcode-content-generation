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

from .caption_scripts import load_snapshot
from .caption_scripts import registries as shared_registries
from .visual_scripts import (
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


@dataclass(frozen=True)
class Row:
    name: str
    user_edit: bool = False
    fail: bool = False
    template: str = TEMPLATE


ROWS = (
    Row("happy"),  # #78 / #16, #27, #142: editable text and logo survive a new background.
    Row("user-edits-kept", user_edit=True),  # #78 / doc 12 QA: never fix a user layer.
    Row("failure-keeps-background", fail=True),  # #78 / #31: preserve the entire document.
    Row("unknown-template", template=NOPE),  # #78 / #69: reject unknown design templates.
)


def _compose_input() -> dict[str, object]:
    return compose(
        ComposeInput(
            post_id="post_elcode_demo",
            version=3,
            template=default_catalogue().get(TEMPLATE),
            poster_copy={"slots": {"headline": {"text": HEADLINE}, "cta": {"text": "Tell us"}}},
            art_direction={
                "template_id": TEMPLATE,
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
    request = fixture_request("regenerate_background", row.name)
    request["package_version_id"] = "pkg_elcode_v3"
    document = _compose_input()
    layers = cast(list[dict[str, object]], document["layers"])
    headline = next(layer for layer in layers if layer["role"] == "headline")
    if row.user_edit:
        headline["last_changed_by"] = "user"
        cast(dict[str, object], headline["props"]).update(colour="#F26A1B", font_size=70)
    cast(dict[str, object], document["canvas"])["template"] = row.template
    cast(dict[str, object], request["input"]).update(
        design_document=document, constraint_text=CONSTRAINT
    )

    model = FakeLLM({V1: [direction_reply(TEMPLATE)]} if row.template != NOPE else {})
    vision = FakeVisionLLM({V3: passing_scores()} if not row.fail and row.template != NOPE else {})
    worker = VisualWorker(fail=row.fail)
    result = VisualHarness(model, vision, worker).submit(request, registries)
    if row.template == NOPE:
        assert_error(result, "invalid_input")
        return

    assert result["status"] == "succeeded", result
    output = mapping(result["output"])
    updated = mapping(output["design_document"])
    assert output["background_fallback_used"] is row.fail
    if row.fail:
        assert updated == document
        assert output["generated_assets"] == []
        assert "A new background could not be generated; the current background was kept." in cast(
            list[str], result["warnings"]
        )
        return

    after = records(updated["layers"])
    assert updated["version"] == document["version"]
    assert [layer["id"] for layer in after] == [layer["id"] for layer in layers]
    assert mapping(after[0]["props"])["asset_id"] != OLD_ASSET
    assets = records(output["generated_assets"])
    assert len(assets) == 3
    assert_generated_assets(assets, worker)
    assert_generated_background(assets[-1], after[0], worker)
    for before, current in zip(layers[1:], after[1:], strict=True):
        if before["type"] == "text" and before["last_changed_by"] != "user":
            assert current["type"] == "text"
            assert current["role"] == before["role"]
            assert mapping(current["props"])["text"] == mapping(before["props"])["text"]
        else:
            assert json.dumps(current, sort_keys=True) == json.dumps(before, sort_keys=True)
    direction = next(call for call in model.calls if call.call.prompt_ref.startswith(f"{V1}@"))
    user = next(msg.content for msg in direction.messages if msg.role == "user")
    assert CONSTRAINT in user
