"""#69: deterministic geometry guards for the pilot poster templates."""

from copy import deepcopy

import pytest

from content_gen.contracts.generated.internal.poster_template_schema import (
    Bbox,
    Decoration,
    Point,
    PosterTemplate,
)
from content_gen.pipelines.visuals.templates import check_template

T1 = {
    "template_id": "template_headline_top_v1",
    "version": "1.0.0",
    "name": "Headline top",
    "description": "Keep the top calm and place the subject below the headline.",
    "canvas": {"w": 1080, "h": 1350, "format": "instagram_static_4_5"},
    "margins": {"top": 80, "right": 80, "bottom": 80, "left": 80},
    "background_modes": ["generate", "asset"],
    "preferred_background_mode": "generate",
    "text_slots": [
        {
            "role": "tag",
            "required": False,
            "bbox": {"x": 80, "y": 80, "w": 480, "h": 48},
            "max_chars": 16,
            "max_lines": 1,
            "font_role": "body",
            "font_size_min": 24,
            "font_size_max": 28,
            "line_height": 1.25,
            "align": "left",
            "valign": "top",
        },
        {
            "role": "headline",
            "required": True,
            "bbox": {"x": 80, "y": 150, "w": 920, "h": 260},
            "max_chars": 38,
            "max_lines": 2,
            "font_role": "headline",
            "font_size_min": 64,
            "font_size_max": 96,
            "line_height": 1.1,
            "align": "left",
            "valign": "top",
        },
        {
            "role": "subhead",
            "required": False,
            "bbox": {"x": 80, "y": 430, "w": 920, "h": 140},
            "max_chars": 70,
            "max_lines": 2,
            "font_role": "body",
            "font_size_min": 32,
            "font_size_max": 40,
            "line_height": 1.25,
            "align": "left",
            "valign": "top",
        },
        {
            "role": "cta",
            "required": False,
            "bbox": {"x": 80, "y": 1150, "w": 560, "h": 100},
            "max_chars": 24,
            "max_lines": 1,
            "font_role": "body",
            "font_size_min": 32,
            "font_size_max": 44,
            "line_height": 1.25,
            "align": "left",
            "valign": "middle",
        },
    ],
    "logo_zone": {
        "anchor": "bottom_end",
        "bbox": {"x": 800, "y": 1170, "w": 200, "h": 100},
    },
    "photo_slot": None,
    "panel": None,
    "scrim": {
        "mode": "gradient",
        "bbox": {"x": 0, "y": 0, "w": 1080, "h": 620},
        "colour_role": "background",
        "opacity": 0.35,
    },
    "text_safe_zones": [
        {"x": 80, "y": 80, "w": 920, "h": 490},
        {"x": 80, "y": 1150, "w": 920, "h": 120},
    ],
    "max_total_words": 16,
}


@pytest.mark.parametrize(
    ("case", "rule"),
    [
        ("valid", None),
        ("outside-canvas", "canvas"),
        ("decoration-outside", "canvas"),
        ("concave-decoration", "decoration"),
        ("in-margin", "margins"),
        ("dup-role", "roles"),
        ("no-headline", "roles"),
        ("overlap-slots", "no overlap"),
        ("overlap-logo", "no overlap"),
        ("touching-ok", None),
        ("unsafe", "safe"),
        ("too-wide", "fit width"),
        ("too-tall", "fit height"),
        ("scrim-null", "scrim"),
        ("scrim-miss", "scrim"),
        ("mode", "modes"),
        ("logo-small", "logo size"),
        ("words", "words"),
    ],
    ids=lambda value: value,
)
def test_template_checks(case: str, rule: str | None) -> None:
    """#69: protect the geometry rule named by each row, including edge-touching."""
    template = PosterTemplate.model_validate(deepcopy(T1))
    tag, headline, subhead, cta = template.text_slots
    # Mutate after boundary validation: dup-role deliberately exceeds the schema's
    # four-slot limit so the independent runtime roles guard is exercised too.
    match case:
        case "outside-canvas":
            headline.bbox.x = 900
        case "decoration-outside":
            template.decorations = [
                Decoration(bbox=Bbox(x=900, y=0, w=200, h=100), colour_role="accent")
            ]
        case "concave-decoration":
            template.decorations = [
                Decoration(
                    bbox=Bbox(x=0, y=0, w=200, h=100),
                    colour_role="accent",
                    points=[
                        Point(x=x, y=y) for x, y in [(0, 0), (1, 0), (0.5, 0.5), (1, 1), (0, 1)]
                    ],
                )
            ]
        case "in-margin":
            cta.bbox.x = 40
        case "dup-role":
            duplicate = tag.model_copy(deep=True)
            duplicate.bbox.y = 600
            template.text_slots.append(duplicate)
            template.text_safe_zones.append(Bbox(x=80, y=600, w=480, h=48))
        case "no-headline":
            template.text_slots.remove(subhead)
            headline.role = "subhead"
        case "overlap-slots":
            subhead.bbox.y = 300
        case "overlap-logo":
            cta.bbox.w = 800
        case "touching-ok":
            subhead.bbox.y = 410
        case "unsafe":
            subhead.bbox.y = 600
        case "too-wide":
            headline.max_chars = 60
        case "too-tall":
            headline.font_size_max = 130
        case "scrim-null":
            template.scrim.mode = "band"
            template.scrim.bbox = None
        case "scrim-miss":
            template.scrim.bbox = Bbox(x=0, y=700, w=1080, h=200)
        case "mode":
            template.preferred_background_mode = "asset"
            template.background_modes = ["generate"]
        case "logo-small":
            template.logo_zone.bbox.w = 100
        case "words":
            template.max_total_words = 40
        case "valid":
            pass
        case _:
            raise AssertionError(f"Unknown scenario: {case}")

    messages = check_template(template)
    if rule is None:
        assert messages == []
    else:
        assert any(message.startswith(f"{template.template_id}: {rule}: ") for message in messages)
