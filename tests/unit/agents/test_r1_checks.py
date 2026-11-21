"""#80 / decision #29: deterministic canvas proposals and feedback routing guards."""

from typing import Literal, cast

import pytest

from content_gen.prompts.blocks.core import mapping, records
from tests.e2e.test_clarify import load_fixture

SCRIM: dict[str, object] = {
    "layer_id": "layer_scrim",
    "role": "scrim",
    "type": "shape",
    "props": {"fill": "#161616", "opacity": 0.35},
    "bbox": {"x": 0, "y": 0, "w": 1080, "h": 620},
}


def fixture_routing() -> dict[str, object]:
    output = mapping(load_fixture("interpret_feedback/happy_path.result.json")["output"])
    return dict(mapping(output["routing"]))


def change(attribute: str, direction: str, value: str | None) -> dict[str, object]:
    return {"attribute": attribute, "direction": direction, "value": value}


@pytest.mark.parametrize(
    ("role", "changes", "expected"),
    [
        ("headline", [change("font_size", "set", "64")], {"font_size": 64}),
        ("headline", [change("font_size", "set", "64px")], {"font_size": 64}),
        ("headline", [change("font_size", "increase", None)], {"font_size": 67}),
        ("headline", [change("font_size", "decrease", None)], {"font_size": 50}),
        ("scrim", [change("opacity", "increase", None)], {"opacity": 0.5}),
        ("scrim", [change("scrim_opacity", "set", "90%")], {"opacity": 0.9}),
        ("scrim", [change("opacity", "increase", "0.8")], {"opacity": 1.0}),
        (
            "headline",
            [change("colour", "set", "#f26a1b"), change("align", "set", "center")],
            {"colour": "#F26A1B", "align": "center"},
        ),
        ("headline", [change("colour", "set", "orange")], None),
        ("headline", [change("colour", "increase", None)], None),
        ("headline", [change("fill", "set", "#F26A1B")], None),
        ("headline", [change("scrim_opacity", "set", "0.5")], None),
        ("headline", [change("w", "increase", None)], {"w": 963}),
        ("headline", [change("x", "increase", "1000")], {"x": 1079}),
        (
            "headline",
            [change("y", "set", "20"), change("h", "increase", "5000")],
            {"y": 20, "h": 1330},
        ),
    ],
)
def test_resolve_patch(
    role: str, changes: list[dict[str, object]], expected: dict[str, object] | None
) -> None:
    """#80 / #29: allowlisted changes resolve in layer units and stay on canvas."""
    from content_gen.agents.r1_checks import PatchError, resolve_patch

    inp = mapping(load_fixture("interpret_feedback/happy_path.request.json")["input"])
    layers = [*records(inp["design_summary"]), SCRIM]
    routing = {**fixture_routing(), "layer_role": role, "changes": changes}
    if expected is None:
        with pytest.raises(PatchError):
            resolve_patch(routing, layers)
    else:
        assert resolve_patch(routing, layers) == {"layer_id": f"layer_{role}", "set": expected}


@pytest.mark.parametrize(
    ("gate", "overrides", "valid"),
    [
        ("canvas", {}, True),
        ("canvas", {"target": "ambiguous", "layer_role": None, "changes": []}, False),
        ("canvas", {"clarifying_question": "Bigger?"}, False),
        ("caption", {}, False),
        ("caption", {"target": "background", "layer_role": "background", "changes": []}, False),
        ("canvas", {"layer_role": "cta"}, False),
        ("canvas", {"target": "caption", "changes": []}, False),
        ("canvas", {"scope": "this_post", "remember": False}, False),
        ("canvas", {"rule_candidate": None}, False),
        ("canvas", {"target": "text_field"}, False),
        ("canvas", {"target": "background", "layer_role": "background", "changes": []}, True),
    ],
    ids=(
        "fixture",
        "missing-question",
        "extra-question",
        "caption-parameter",
        "caption-background",
        "missing-layer",
        "caption-layer",
        "ignored-tick",
        "missing-rule",
        "text-changes",
        "new-background",
    ),
)
def test_routing_errors(
    gate: Literal["caption", "canvas"], overrides: dict[str, object], valid: bool
) -> None:
    """#80 / #29: reject routes incompatible with the gate, layer, question or remember intent."""
    from content_gen.agents.r1_checks import routing_errors
    from content_gen.agents.r1_feedback import FeedbackInput

    data = mapping(load_fixture("interpret_feedback/happy_path.request.json")["input"])
    inp = FeedbackInput(
        comment=str(data["comment"]),
        gate=gate,
        remember_ticked=cast(bool, data["remember_ticked"]),
        design_summary=tuple(records(data["design_summary"])),
        recent_diff=(),
        caption=str(data["caption"]),
        language="en",
    )
    assert (routing_errors({**fixture_routing(), **overrides}, inp) == []) is valid
