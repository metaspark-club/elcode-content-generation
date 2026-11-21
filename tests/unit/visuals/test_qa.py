"""#76: deterministic poster QA and fixes on editable composer output."""

import json
from copy import deepcopy
from typing import cast

import pytest

from content_gen.contracts import validate_payload
from content_gen.pipelines.visuals.composer import ComposeInput, GeneratedBackground, compose
from content_gen.pipelines.visuals.templates import default_catalogue

from .test_composer import (
    _ELCODE_LOGO,
    _LONG_HEADLINE,
    _SNAPSHOTS,
    _STATEMENT,
    _T1,
    _art_direction,
    _poster_copy,
)

_Record = dict[str, object]
_HEADLINE = "layer_headline"
_CTA = "layer_cta"
_SCRIM = "layer_scrim"


def _layers(doc: _Record) -> list[_Record]:
    # The composer and the fix result are validated against the design schema.
    return cast(list[_Record], doc["layers"])


def _props(layer: _Record) -> _Record:
    return cast(_Record, layer["props"])


def _texts(doc: _Record) -> dict[object, object]:
    return {layer["id"]: _props(layer)["text"] for layer in _layers(doc) if layer["type"] == "text"}


@pytest.mark.parametrize(
    ("case", "expected_issues"),
    [
        pytest.param("clean", (), id="clean"),  # #76 / #27: leave a clean design intact.
        pytest.param("recolour", (("contrast", _HEADLINE),), id="recolour"),  # #76 / #18
        pytest.param("add-scrim", (("contrast", _HEADLINE),), id="add-scrim"),  # #76 / #27
        pytest.param("raise-scrim", (("contrast", _HEADLINE),), id="raise-scrim"),  # #76 / #27
        pytest.param(
            "shrink-to-fit", (("text_fit", _HEADLINE),), id="shrink-to-fit"
        ),  # #76 / #16, #69
        pytest.param("unfixable-fit", (("text_fit", _CTA),), id="unfixable-fit"),  # #76 / #16, #5
        pytest.param("safe-zone", (("safe_zone", _HEADLINE),), id="safe-zone"),  # #76 / #69
        pytest.param(
            "off-brand-colour", (("tokens", _HEADLINE),), id="off-brand-colour"
        ),  # #76 / #18
        pytest.param("off-brand-font", (("tokens", _HEADLINE),), id="off-brand-font"),  # #76 / #18
        pytest.param(  # #76 / doc 13 s6.logos: clear space is optional, in artboard units.
            "logo-clear-space", (("logo_clear_space", _CTA),), id="logo-clear-space"
        ),
        pytest.param(  # #76 / doc 13 s6.logos: minimum size applies to the shorter side.
            "logo-min-size", (("logo_min_size", "layer_logo"),), id="logo-min-size"
        ),
        pytest.param(  # #76 / #5: missing tones warn without blocking.
            "unknown-tone",
            (("contrast_unknown", _HEADLINE), ("contrast_unknown", _CTA)),
            id="unknown-tone",
        ),
        pytest.param("user-layer", (("contrast", _HEADLINE),), id="user-layer"),  # #76 / #27
        pytest.param("deterministic", (("contrast", _HEADLINE),), id="deterministic"),  # #76 / #5
    ],
)
def test_qa(case: str, expected_issues: tuple[tuple[str, str], ...]) -> None:
    """#76: check and fix each case without changing its approved text or input document."""
    snapshot: _Record = json.loads((_SNAPSHOTS / "elcode_full.json").read_bytes())
    shrink = case == "shrink-to-fit"
    scrim_case = case in {"add-scrim", "raise-scrim", "deterministic"}
    template = default_catalogue().get(_STATEMENT if shrink else _T1)
    cta = None if scrim_case or shrink else "x" * 40 if case == "unfixable-fit" else "Tell us"
    doc = compose(
        ComposeInput(
            post_id="post_elcode_demo",
            version=1,
            template=template,
            poster_copy=_poster_copy(
                _LONG_HEADLINE if shrink else "Many skills, one project.", cta
            ),
            art_direction=_art_direction(
                template.template_id,
                template.logo_zone.anchor,
                "#D9D9D9",
                scrim=case == "raise-scrim",
            ),
            assets={"logo_choice": _ELCODE_LOGO, "ranked": []},
            background=GeneratedBackground(
                "asset_elcode_bg_01", "fixture-image", 41, "visual.art_director@1.0.0"
            ),
            language="en",
        ),
        snapshot,
    ).document
    layers = {layer["id"]: layer for layer in _layers(doc)}
    headline = layers[_HEADLINE]
    match case:
        case "recolour" | "user-layer":
            _props(headline)["colour"] = "#FFFFFF"
            if case == "user-layer":
                headline["last_changed_by"] = "user"
        case "raise-scrim":
            _props(layers[_SCRIM])["opacity"] = 0.0
        case "shrink-to-fit":
            _props(headline)["font_size"] = 80
        case "safe-zone":
            cast(_Record, headline["bbox"])["y"] = 700
        case "off-brand-colour":
            _props(headline)["colour"] = "#123456"
        case "off-brand-font":
            _props(headline)["font_family"] = "Comic Sans"
        case "logo-clear-space":
            cast(_Record, layers[_CTA]["bbox"])["w"] = 700

    # Keep the cases collectable and exercise composition before the phase 1 red import.
    from content_gen.adapters.fakes.font_metrics import ApproxFontMetrics
    from content_gen.pipelines.visuals.qa import QaFixResult, auto_fix, check_design

    metrics = ApproxFontMetrics()
    tones = (
        {}
        if case == "unknown-tone"
        else {"layer_background": "#777777" if scrim_case else "#D9D9D9"}
    )
    if case in {"logo-clear-space", "logo-min-size"}:
        with_logo_rule = deepcopy(snapshot)
        fields = cast(_Record, with_logo_rule["fields"])
        logos = cast(list[_Record], fields["s6.logos"])
        logo = next(logo for logo in logos if logo["asset_id"] == _ELCODE_LOGO)
        if case == "logo-clear-space":
            logo["clear_space"] = 40
            without_rule = check_design(doc, template, snapshot, metrics=metrics, image_tones=tones)
            assert not any(issue.code == "logo_clear_space" for issue in without_rule.issues)
        else:
            logo["min_size"] = 120
        snapshot = with_logo_rule

    report = check_design(doc, template, snapshot, metrics=metrics, image_tones=tones)
    assert tuple((issue.code, issue.layer_id) for issue in report.issues) == expected_issues
    if case in {"clean", "unknown-tone"}:
        assert report.passed
    if case in {"logo-clear-space", "logo-min-size", "unknown-tone"}:
        return

    before = deepcopy(doc)

    def fix() -> QaFixResult:
        result = auto_fix(doc, template, snapshot, metrics=metrics, image_tones=tones)
        validate_payload("schemas/design_document.schema.json", result.document)
        assert _texts(result.document) == _texts(before)
        assert doc == before
        return result

    result = fix()
    fixed_layers = {layer["id"]: layer for layer in _layers(result.document)}
    fixed_headline = fixed_layers[_HEADLINE]
    assert result.warnings == tuple(issue.message for issue in result.report.issues)
    match case:
        case "clean":
            assert result.fixes == ()
            assert result.document == before
        case "recolour" | "off-brand-colour":
            assert _props(fixed_headline)["colour"] == "#161616"
            assert fixed_headline["last_changed_by"] == "system"
            assert result.report.passed
        case "add-scrim":
            ids = [layer["id"] for layer in _layers(result.document)]
            assert ids.index(_SCRIM) + 1 == ids.index(_HEADLINE)
            scrim = fixed_layers[_SCRIM]
            assert (scrim["type"], scrim["role"]) == ("shape", "scrim")
            assert _props(scrim) == {"fill": "#161616", "opacity": 0.4}
            assert scrim["bbox"] == {"x": 0, "y": 0, "w": 1080, "h": 620}
            assert cast(_Record, scrim["provenance"])["node"] == "qa"
            assert _props(fixed_headline)["colour"] == "#FFFFFF"
            assert result.report.passed
        case "raise-scrim":
            scrims = [layer for layer in _layers(result.document) if layer["role"] == "scrim"]
            assert len(scrims) == 1
            assert _props(scrims[0])["opacity"] == 0.15
            assert _props(fixed_headline)["colour"] == "#FFFFFF"
            assert result.report.passed
        case "shrink-to-fit":
            assert _props(fixed_headline)["font_size"] == 72
            assert result.report.passed
        case "unfixable-fit" | "safe-zone" | "off-brand-font":
            assert (
                tuple((issue.code, issue.layer_id) for issue in result.report.issues)
                == expected_issues
            )
            assert not result.report.passed
            if case == "unfixable-fit":
                assert _props(fixed_layers[_CTA])["font_size"] == 32
            elif case == "safe-zone":
                assert result.document == before
            else:
                assert not any("font" in entry.casefold() for entry in result.fixes)
        case "user-layer":
            assert fixed_headline == headline
            assert {(issue.code, issue.layer_id) for issue in result.report.issues} == {
                ("contrast", _HEADLINE),
                ("user_layer", _HEADLINE),
            }
            assert not result.report.passed
        case "deterministic":
            assert result == fix()
        case _:
            raise AssertionError(f"Unknown QA scenario: {case}")


@pytest.mark.parametrize(
    ("base", "overlays", "expected"),
    [
        pytest.param("#FFFFFF", [("#000000", 0.5)], "#808080", id="half-opacity"),
        pytest.param("#777777", [], "#777777", id="no-overlay"),
        pytest.param("#FFFFFF", [("#000000", 1.0)], "#000000", id="opaque-overlay"),
    ],
)
def test_effective_colour(base: str, overlays: list[tuple[str, float]], expected: str) -> None:
    """#76 / #27: blend the scrim with the layer below when measuring contrast."""
    from content_gen.pipelines.visuals.qa import effective_colour

    assert effective_colour(base, overlays) == expected
