"""#75: compose an editable design from approved copy, template geometry and brand tokens."""

import json
from pathlib import Path

import pytest

from content_gen.adapters.fakes.font_metrics import ApproxFontMetrics
from content_gen.contracts.shared import validate_shared
from content_gen.pipelines.visuals.qa import check_design
from content_gen.pipelines.visuals.templates import default_catalogue
from content_gen.prompts.blocks.core import mapping, records

_SNAPSHOTS = Path(__file__).resolve().parents[3] / "contracts/fixtures/context_snapshot"
_T1 = "template_headline_top_v1"
_T3 = "template_photo_hero_v1"
_T4 = "template_split_block_v1"
_STATEMENT = "template_statement_v1"
_ELCODE_LOGO = "asset_elcode_logo"
_ELCODE_PHOTO = "asset_elcode_photo_01"
_BLOOM_LOGO = "asset_bloom_logo_wordmark_rye"
_LONG_HEADLINE = (
    "Light folds shape quiet forms under clean skies while small edges catch every final gleam."
)


def _poster_copy(headline: str, cta: str | None) -> dict[str, object]:
    def slot(text: str) -> dict[str, object]:
        return {
            "text": text,
            "source_span": text,
            "modified": False,
            "meaning_risk": "none",
            "review_required": False,
        }

    return {
        "slots": {
            "headline": slot(headline),
            "cta": slot(cta) if cta is not None else None,
            "subhead": None,
            "tag": None,
        },
        "total_words": len(headline.split()) + len((cta or "").split()),
        "meaning_risk": "none",
        "notes": "Verbatim extracts.",
    }


def _art_direction(
    template_id: str, logo_zone: str, palette_hex: str, *, scrim: bool
) -> dict[str, object]:
    return {
        "template_id": template_id,
        "layout_intent": {
            "focal_point": {"x": 0.5, "y": 0.5},
            "subject_box": None,
            "text_regions": [],
            "calm_regions": [],
            "logo_zone": logo_zone,
        },
        "cutout": {"needed": False, "asset_id": None, "reason": "Use separate editable layers."},
        "background": {
            "prompt": (
                f"A paper sculpture rests on a smooth matte surface ({palette_hex}). "
                "Soft light reveals its folds, with gentle shadows tracing the paper edges. "
                "The centre holds the sculptural forms while the surrounding areas stay plain "
                "and calm. Subtle paper grain adds texture to the quiet composition."
            ),
            "palette": [palette_hex],
            "aspect": "4:5",
            "composition_note": "Keep the areas reserved for text calm.",
            "seeds": 2,
        },
        "scrim": {"needed": scrim, "colour": "#161616", "opacity": 0.4},
        "alt_text_draft": "A folded paper sculpture on a matte surface.",
        "rationale": "The open space leaves room for the approved copy.",
        "warnings": [],
        "needs_input": [],
    }


@pytest.mark.parametrize(
    ("case", "template_id"),
    [
        pytest.param("t1-generated", _T1, id="t1-generated"),  # #27, #16, #18
        pytest.param("t1-scrim", _T1, id="t1-scrim"),  # #27, #69
        pytest.param("t3-photo-hero", _T3, id="t3-photo-hero"),  # #27, #18, #69
        pytest.param("t3-no-hero", _T3, id="t3-no-hero"),  # #27, #69
        pytest.param("t4-photo-background", _T4, id="t4-photo-background"),  # #31, #27
        pytest.param("solid-fallback", _T1, id="solid-fallback"),  # #31, #18
        pytest.param("sparse-font-token", _T1, id="sparse-font-token"),  # #87
        pytest.param("font-fit", _STATEMENT, id="font-fit"),  # #69, #16
        pytest.param("overflow-warning", _T1, id="overflow-warning"),  # #69, #16
        pytest.param("bloom-brand", _T1, id="bloom-brand"),  # #18, brand isolation
        pytest.param("foreign-logo", _T1, id="foreign-logo"),  # #27, brand isolation
        pytest.param("template-mismatch", _T1, id="template-mismatch"),  # #69
    ],
)
def test_compose(case: str, template_id: str) -> None:
    """#75: enforce the layer, template and brand decision named by each row."""
    from content_gen.pipelines.visuals.composer import (
        BackgroundChoice,
        ComposeError,
        ComposeInput,
        GeneratedBackground,
        PhotoBackground,
        SolidBackground,
        compose,
    )

    bloom = case == "bloom-brand"
    snapshot_name = {
        "bloom-brand": "bloom_bakery_full",
        "sparse-font-token": "elcode_minimal",
    }.get(case, "elcode_full")
    snapshot: dict[str, object] = json.loads((_SNAPSHOTS / f"{snapshot_name}.json").read_bytes())
    template = default_catalogue().get(template_id)
    logo = _BLOOM_LOGO if bloom or case == "foreign-logo" else _ELCODE_LOGO
    hero = case in {"t3-photo-hero", "t4-photo-background"}
    assets: dict[str, object] = {
        "logo_choice": logo,
        "ranked": [{"id": _ELCODE_PHOTO, "use": "hero", "reason": "Approved photo.", "fit": 1}]
        if hero
        else [],
    }
    # Use a dark image palette for the hero row to distinguish panel contrast from image contrast.
    palette_hex = {"t3-photo-hero": "#161616", "bloom-brand": "#F3E5CB"}.get(case, "#D9D9D9")
    art = _art_direction(
        _T3 if case == "template-mismatch" else template_id,
        template.logo_zone.anchor,
        palette_hex,
        scrim=case == "t1-scrim",
    )
    background: BackgroundChoice
    match case:
        case "t4-photo-background":
            background = PhotoBackground(_ELCODE_PHOTO)
        case "bloom-brand":
            background = PhotoBackground("asset_bloom_photo_01")
        case "solid-fallback":
            background = SolidBackground()
        case _:
            background = GeneratedBackground(
                "asset_elcode_bg_01", "fixture-image", 41, "visual.art_director@1.0.0"
            )

    headlines = (
        (_LONG_HEADLINE, "Make room.") if case == "font-fit" else ("Many skills,  one project.",)
    )
    cta = None if case == "font-fit" else "x" * 40 if case == "overflow-warning" else "Tell us"
    for headline in headlines:
        inp = ComposeInput(
            post_id="post_bloom_demo" if bloom else "post_elcode_demo",
            version=1,
            template=template,
            poster_copy=_poster_copy(headline, cta),
            art_direction=art,
            assets=assets,
            background=background,
            language="en",
        )
        error = {"foreign-logo": r"(?i)logo", "template-mismatch": r"(?i)template"}.get(case)
        if error is not None:
            with pytest.raises(ComposeError, match=error):
                compose(inp, snapshot)
            return

        result = compose(inp, snapshot)
        validate_shared("design-document", result.document)
        doc = result.document
        layer_rows = records(doc["layers"])
        ids = [row["id"] for row in layer_rows]
        layers = {row["id"]: row for row in layer_rows}
        bg = layer_rows[0]
        headline_props = mapping(layers["layer_headline"]["props"])
        assert headline_props["text"] == headline
        if cta is not None:
            assert mapping(layers["layer_cta"]["props"])["text"] == cta

        match case:
            case "t1-generated":
                assert ids == ["layer_background", "layer_headline", "layer_cta", "layer_logo"]
                assert mapping(bg["provenance"])["node"] == "image"
                seed = mapping(bg["provenance"])["seed"]
                assert seed is not None
                assert seed == 41
                assert headline_props["font_family"] == "Inter"
                assert headline_props["font_weight"] == 700
                assert headline_props["colour"] == "#161616"
                cta_props = mapping(layers["layer_cta"]["props"])
                assert cta_props["font_family"] == "IBM Plex Sans"
                assert cta_props["font_weight"] == 400
                assert cta_props["colour"] == "#161616"
            case "t1-scrim":
                assert (
                    ids.index("layer_scrim") < ids.index("layer_headline") < ids.index("layer_cta")
                )
                assert layers["layer_scrim"]["bbox"] == {
                    "x": 0,
                    "y": 0,
                    "w": 1080,
                    "h": 620,
                }
                assert mapping(layers["layer_scrim"]["props"]) == {
                    "fill": "#161616",
                    "opacity": 0.4,
                }
                assert headline_props["colour"] == "#FFFFFF"
            case "t3-photo-hero":
                photo = layers["layer_photo"]
                assert template.photo_slot is not None
                assert photo["bbox"] == template.photo_slot.bbox.model_dump()
                assert mapping(photo["props"])["asset_id"] == _ELCODE_PHOTO
                assert mapping(layers["layer_panel"]["props"])["fill"] == "#D9D9D9"
                assert headline_props["colour"] == "#161616"
                assert mapping(layers["layer_cta"]["props"])["colour"] == "#161616"
            case "t3-no-hero":
                assert "layer_photo" not in layers
                assert (
                    "No approved photo for the photo slot; the background fills it."
                    in result.warnings
                )
            case "t4-photo-background":
                assert bg["type"] == "image"
                assert mapping(bg["props"])["asset_id"] == _ELCODE_PHOTO
                assert "layer_photo" not in layers
                assert "layer_panel" in layers
            case "solid-fallback":
                assert (bg["type"], bg["role"], bg["last_changed_by"]) == (
                    "shape",
                    "background",
                    "system",
                )
                assert mapping(bg["props"])["fill"] == "#D9D9D9"
            case "sparse-font-token":
                for props in (headline_props, mapping(layers["layer_cta"]["props"])):
                    assert props["font_family"] == "Inter"
                    assert props["font_weight"] == 400
                report = check_design(
                    doc, template, snapshot, metrics=ApproxFontMetrics(), image_tones={}
                )
                assert all(issue.code != "tokens" for issue in report.issues)
            case "font-fit":
                # Four of the five-letter words need 23 columns per line. 72 px is
                # the largest even size with room for 23 columns in the statement box.
                assert headline_props["font_size"] == (72 if headline == _LONG_HEADLINE else 80)
                assert "headline text may overflow its slot." not in result.warnings
            case "overflow-warning":
                assert mapping(layers["layer_cta"]["props"])["font_size"] == 32
                assert "cta text may overflow its slot." in result.warnings
                assert "headline text may overflow its slot." not in result.warnings
            case "bloom-brand":
                assert headline_props["font_family"] == "Fraunces"
                assert mapping(layers["layer_cta"]["props"])["font_family"] == "Source Sans 3"
                assert (
                    doc["tokens_ref"]
                    == f"pkg_{snapshot['brand_id']}_v{snapshot['package_version']}"
                )
                assert "elcode" not in json.dumps(result.document).casefold()
            case _:
                raise AssertionError(f"Unknown composer scenario: {case}")


def test_contrast_math() -> None:
    """#75 / #18: use WCAG contrast to choose readable brand text colours."""
    from content_gen.pipelines.visuals.composer import contrast_ratio

    assert contrast_ratio("#000000", "#FFFFFF") == pytest.approx(21, abs=0.01)
    assert contrast_ratio("#777777", "#777777") == 1
