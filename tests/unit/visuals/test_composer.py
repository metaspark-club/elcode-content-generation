"""#75: compose an editable design from approved copy, template geometry and brand tokens."""

import json
from pathlib import Path
from typing import cast

import pytest

from content_gen.adapters.fakes.font_metrics import ApproxFontMetrics
from content_gen.contracts.shared import validate_shared
from content_gen.pipelines.visuals.qa import check_design
from content_gen.pipelines.visuals.template_contrast import contrast_ratio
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
        pytest.param("t1-authored-overlay", _T1, id="t1-authored-overlay"),  # #27, #69
        pytest.param("t3-photo-hero", _T3, id="t3-photo-hero"),  # #27, #18, #69
        pytest.param("t3-no-hero", _T3, id="t3-no-hero"),  # #27, #69
        pytest.param("t4-photo-background", _T4, id="t4-photo-background"),  # #31, #27
        pytest.param("solid-fallback", _T1, id="solid-fallback"),  # #31, #18
        pytest.param("sparse-font-token", _T1, id="sparse-font-token"),  # #87
        pytest.param("low-contrast-brand", _T1, id="low-contrast-brand"),  # P4.1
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
    if case == "low-contrast-brand":
        cast(dict[str, object], snapshot["fields"])["s6.colours"] = [
            {"role": "background", "hex": "#777777"}
        ]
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
        scrim=case == "t1-authored-overlay",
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
        (_LONG_HEADLINE[:72].rsplit(" ", 1)[0], "Make room.")
        if case == "font-fit"
        else ("Many skills,  one project.",)
    )
    cta = None if case == "font-fit" else "x" * 48 if case == "overflow-warning" else "Tell us"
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

        if case == "low-contrast-brand":
            cast(dict[str, object], inp.poster_copy["slots"])["tag"] = {"text": "Ideas"}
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
                assert ids[0] == "layer_background"
                assert ids[-3:] == ["layer_headline", "layer_cta", "layer_logo"]
                assert ids[1] == "layer_layout_decoration_1"
                assert mapping(bg["provenance"])["node"] == "image"
                assert mapping(bg["provenance"])["seed"] == 41
                assert headline_props["font_family"] == "Inter"
                assert headline_props["font_weight"] == 900
                assert headline_props["colour"] == "#161616"
                assert headline_props["text_case"] == "upper"
                assert headline_props["italic"] is True
                assert headline_props["letter_spacing"] == -1
                cta_props = mapping(layers["layer_cta"]["props"])
                assert cta_props["font_family"] == "IBM Plex Sans"
                assert cta_props["font_weight"] == 800
                assert cta_props["colour"] == "#161616"
            case "t1-authored-overlay":
                assert all(layer["role"] != "scrim" for layer in layer_rows)
                assert ids.index("layer_layout_decoration_2") < ids.index("layer_headline")
            case "t3-photo-hero":
                photo = layers["layer_photo"]
                assert template.photo_slot is not None
                assert photo["bbox"] == template.photo_slot.bbox.model_dump()
                assert mapping(photo["props"])["asset_id"] == _ELCODE_PHOTO
                assert ids[1:3] == ["layer_photo", "layer_layout_decoration_1"]
                assert headline_props["colour"] == "#161616"
            case "t3-no-hero":
                assert "layer_photo" not in layers
                assert template.photo_slot is not None
                assert bg["bbox"] == template.photo_slot.bbox.model_dump()
                assert not result.warnings
            case "t4-photo-background":
                assert bg["type"] == "image"
                assert mapping(bg["props"])["asset_id"] == _ELCODE_PHOTO
                assert template.photo_slot is not None
                assert bg["bbox"] == template.photo_slot.bbox.model_dump()
                assert "layer_photo" not in layers
                assert ids[1] == "layer_layout_decoration_1"
            case "solid-fallback":
                assert (bg["type"], bg["role"], bg["last_changed_by"]) == (
                    "shape",
                    "background",
                    "system",
                )
                assert mapping(bg["props"])["fill"] == "#D9D9D9"
            case "sparse-font-token":
                assert headline_props["font_family"] == "Inter"
                assert headline_props["font_weight"] == 900
                assert mapping(layers["layer_cta"]["props"])["font_weight"] == 800
                report = check_design(
                    doc, template, snapshot, metrics=ApproxFontMetrics(), image_tones={}
                )
                assert all(issue.code != "tokens" for issue in report.issues)
            case "low-contrast-brand":
                assert headline_props["colour"] == "#000000"
                chip = mapping(layers["layer_layout_backing_tag"]["props"])
                tag = mapping(layers["layer_tag"]["props"])
                assert chip["fill"] == "#777777"
                assert tag["colour"] == "#000000"
            case "font-fit":
                limit = next(slot for slot in template.text_slots if slot.role == "headline")
                assert isinstance(size := headline_props["font_size"], int | float)
                assert limit.font_size_min <= size <= limit.font_size_max
                assert (size == limit.font_size_max) is (headline == "Make room.")
                assert "headline text may overflow its slot." not in result.warnings
            case "overflow-warning":
                assert mapping(layers["layer_cta"]["props"])["font_size"] == 24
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
    assert contrast_ratio("#000000", "#FFFFFF") == pytest.approx(21, abs=0.01)
    assert contrast_ratio("#777777", "#777777") == 1


@pytest.mark.parametrize("template_id", tuple(default_catalogue().templates))
@pytest.mark.parametrize("long_copy", [False, True], ids=["short", "long"])
def test_catalogue_copy(template_id: str, long_copy: bool) -> None:
    """P4.1: every template stays readable at its copy budgets and emits editable layers."""
    from content_gen.pipelines.visuals.composer import (
        ComposeInput,
        CutoutLayer,
        GeneratedBackground,
        compose,
    )

    template = default_catalogue().get(template_id)
    snapshot = json.loads((_SNAPSHOTS / "elcode_full.json").read_bytes())
    texts = {
        "tag": "Ideas for your teams",
        "headline": "Meet the right team for the next big idea you want to bring to life now",
        "subhead": (
            "Work with our team to bring clear ideas and thoughtful direction to each step "
            "of your next project."
        ),
        "cta": "Tell us what you want to build with your team",
    }
    slots: dict[str, object] = {}
    for slot in template.text_slots:
        if long_copy:
            text = texts[slot.role][: slot.max_chars]
            if len(texts[slot.role]) > slot.max_chars and texts[slot.role][slot.max_chars] != " ":
                text = text.rsplit(" ", 1)[0]
            assert len(text) >= slot.max_chars - 12
        else:
            text = {
                "headline": "Build with us",
                "subhead": "Make it count",
                "cta": "Tell us",
                "tag": "Ideas",
            }[slot.role]
        slots[slot.role] = {"text": text}

    metrics = ApproxFontMetrics()
    result = compose(
        ComposeInput(
            post_id="post_elcode_demo",
            version=1,
            template=template,
            poster_copy={"slots": slots},
            art_direction=_art_direction(
                template_id, template.logo_zone.anchor, "#D9D9D9", scrim=False
            ),
            assets={
                "logo_choice": _ELCODE_LOGO,
                "ranked": [{"id": _ELCODE_PHOTO, "use": "hero"}] if template.photo_slot else [],
            },
            background=GeneratedBackground("asset_elcode_bg_01", "fixture-image", 41, "v1@1.0.0"),
            language="en",
            cutout=CutoutLayer(_ELCODE_PHOTO, "asset_mask", "Portrait", "fixture", None, "v1@1.0.0")
            if template.cutout_slot
            else None,
        ),
        snapshot,
        metrics=metrics,
    )
    document = result.document
    validate_shared("design-document", document)
    layers = records(document["layers"])
    by_id = {layer["id"]: layer for layer in layers}
    assert by_id["layer_logo"]["bbox"] == template.logo_zone.bbox.model_dump()
    for position, decoration in enumerate(template.decorations or [], 1):
        layer = by_id[f"layer_layout_decoration_{position}"]
        assert layer["role"] == "decoration"
        assert layer["bbox"] == decoration.bbox.model_dump()
        props = mapping(layer["props"])
        assert props["opacity"] == (1 if decoration.opacity is None else decoration.opacity)
        if decoration.points:
            assert props["points"] == [point.model_dump() for point in decoration.points]
        assert layers.index(layer) < next(
            i for i, row in enumerate(layers) if row["type"] == "text"
        )
    for slot in template.text_slots:
        layer = by_id[f"layer_{slot.role}"]
        props = mapping(layer["props"])
        assert props["text"] == mapping(slots[slot.role])["text"]
        assert "lines" not in props
        assert isinstance(size := props["font_size"], int | float)
        assert max(24, slot.font_size_min) <= size <= slot.font_size_max
        assert props["valign"] == slot.valign
        assert props.get("text_case") == slot.case
        assert props.get("italic") == slot.italic
        assert props.get("letter_spacing") == slot.letter_spacing
        if slot.backing_colour_role:
            backing = by_id[f"layer_layout_backing_{slot.role}"]
            assert backing["role"] == "decoration"
            assert layers.index(backing) < layers.index(layer)
            assert (
                contrast_ratio(str(props["colour"]), str(mapping(backing["props"])["fill"])) >= 4.5
            )
    if template.cutout_slot:
        assert by_id["layer_cutout"]["bbox"] == template.cutout_slot.bbox.model_dump()
        assert mapping(by_id["layer_layout_scrim"]["props"])["gradient"] == {
            "angle": 90,
            "stops": [
                {"offset": 0, "colour": "#D9D9D9", "opacity": 1},
                {"offset": 1, "colour": "#D9D9D9", "opacity": 0},
            ],
        }
    report = check_design(document, template, snapshot, metrics=metrics, image_tones={})
    assert not {issue.code for issue in report.issues} & {"text_fit", "contrast", "tokens"}, report
    if template.decorations:
        assert all(issue.code != "contrast_unknown" for issue in report.issues)
