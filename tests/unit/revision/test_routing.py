"""#81: R1 targets select the cheapest next step without applying changes."""

from dataclasses import dataclass, replace
from typing import Literal, cast

import pytest

from content_gen.agents.r1_feedback import FeedbackInput
from content_gen.contracts.shared import operation_schema, validate_shared
from content_gen.prompts.blocks.core import mapping, records
from tests.e2e.test_clarify import load_fixture
from tests.unit.agents.test_r1_checks import SCRIM, fixture_routing

DATA = mapping(load_fixture("interpret_feedback/happy_path.request.json")["input"])
HEADLINE = records(DATA["design_summary"])[0]
CTA = {
    **HEADLINE,
    "layer_id": "layer_cta",
    "role": "cta",
    "props": {**mapping(HEADLINE["props"]), "text": "Tell us"},
}
FEEDBACK = FeedbackInput(
    comment=str(DATA["comment"]),
    gate="canvas",
    remember_ticked=cast(bool, DATA["remember_ticked"]),
    design_summary=(HEADLINE, CTA, SCRIM),
    recent_diff=(),
    caption=str(DATA["caption"]),
    language="en",
)
ROUTING = fixture_routing()
CONSTRAINT = ROUTING["constraint_text"]
FIELD = {"comment": CONSTRAINT, "caption": FEEDBACK.caption}
CANVAS_CONTEXT = {
    "comment": FEEDBACK.comment,
    "design_summary": "\n".join(
        ("headline: Need different skills for one project?", "cta: Tell us", "scrim (shape)")
    ),
}
QUESTION = "Bigger or bolder?"


@dataclass(frozen=True)
class Row:
    routing: dict[str, object]
    action: str | None = None  # None expects RoutingError.
    input: dict[str, object] | None = None
    app_fills: tuple[str, ...] = ()
    gate: Literal["caption", "canvas"] = "canvas"
    with_patch: bool = False


ROWS = (
    pytest.param(Row({}, "apply_patch", with_patch=True), id="#81-#29-local-patch"),
    pytest.param(
        Row(
            {"confidence": 0.4, "clarifying_question": QUESTION},
            "content.clarify",
            {"ambiguity": QUESTION, "context": CANVAS_CONTEXT},
            with_patch=True,
        ),
        id="#81-#29-low-confidence-before-patch",
    ),
    pytest.param(Row({}), id="#81-#29-patch-required"),
    pytest.param(
        Row(
            {"target": "text_field", "changes": []},
            "content.rewrite_caption_field",
            {
                **FIELD,
                "target_kind": "layer",
                "field_role": "headline",
                "layer_id": "layer_headline",
                "current_text": "Need different skills for one project?",
            },
            ("max_chars", "snapshot"),
        ),
        id="#81-#17-rewrite-headline",
    ),
    pytest.param(
        Row(
            {"target": "text_field", "layer_role": "cta", "changes": []},
            "content.rewrite_caption_field",
            {
                **FIELD,
                "target_kind": "layer",
                "field_role": "cta",
                "layer_id": "layer_cta",
                "current_text": "Tell us",
            },
            ("max_chars", "snapshot"),
        ),
        id="#81-#17-rewrite-canvas-cta",
    ),
    pytest.param(
        Row({"target": "text_field", "layer_role": "logo", "changes": []}),
        id="#81-doc12-E-no-logo-text-rewrite",
    ),
    pytest.param(
        Row(
            {"target": "text_field", "layer_role": None, "changes": []},
            "content.rewrite_caption_field",
            {**FIELD, "target_kind": "caption", "field_role": "hook"},
            ("current_text", "max_chars", "snapshot"),
            gate="caption",
        ),
        id="#81-#17-rewrite-caption-hook",
    ),
    pytest.param(
        Row(
            {"target": "text_field", "layer_role": "cta", "changes": []},
            "content.rewrite_caption_field",
            {**FIELD, "target_kind": "caption", "field_role": "cta"},
            ("current_text", "max_chars", "snapshot"),
            gate="caption",
        ),
        id="#81-#17-rewrite-caption-cta",
    ),
    pytest.param(
        Row(
            {"target": "caption", "layer_role": None, "changes": [], "confidence": 0.5},
            "content.generate_captions",
            {"revision_instructions": CONSTRAINT},
            ("brief", "previous_candidates", "snapshot"),
        ),
        id="#81-#17-#29-regenerate-caption-at-threshold",
    ),
    pytest.param(
        Row(
            {"target": "background", "layer_role": "background", "changes": []},
            "content.regenerate_background",
            {"constraint_text": CONSTRAINT},
            ("design_document", "snapshot"),
        ),
        id="#81-doc12-E-regenerate-background",
    ),
    pytest.param(
        Row({"target": "background", "layer_role": "background", "changes": []}, gate="caption"),
        id="#81-doc12-E-background-needs-canvas",
    ),
    pytest.param(
        Row(
            {
                "target": "ambiguous",
                "layer_role": None,
                "changes": [],
                "clarifying_question": QUESTION,
            },
            "content.clarify",
            {"ambiguity": QUESTION, "context": CANVAS_CONTEXT},
        ),
        id="#81-#29-clarify-canvas",
    ),
    pytest.param(
        Row(
            {
                "target": "ambiguous",
                "layer_role": None,
                "changes": [],
                "clarifying_question": QUESTION,
            },
            "content.clarify",
            {"ambiguity": QUESTION, "context": {"comment": FEEDBACK.comment}},
            gate="caption",
        ),
        id="#81-#29-clarify-caption",
    ),
    pytest.param(
        Row(
            {"confidence": 0.4, "clarifying_question": None},
            "content.clarify",
            {
                "ambiguity": "Which part of the post should change, and how?",
                "context": CANVAS_CONTEXT,
            },
        ),
        id="#81-#29-default-question",
    ),
)


def validate_completed_input(
    action: str, payload: dict[str, object], fills: tuple[str, ...]
) -> None:
    captions = mapping(load_fixture("generate_captions/happy_path.request.json")["input"])
    generated = mapping(load_fixture("generate_captions/happy_path.result.json")["output"])
    background = mapping(load_fixture("regenerate_background/happy_path.request.json")["input"])
    placeholders = {
        "max_chars": 60,
        "current_text": "Need different skills?",
        "brief": captions["brief"],
        "snapshot": captions["snapshot"],
        # The request schema requires at least one candidate when the key is present.
        "previous_candidates": records(generated["candidates"])[:1],
        "design_document": background["design_document"],
    }
    assert set(payload).isdisjoint(fills)
    completed = {**payload, **{field: placeholders[field] for field in fills}}
    validate_shared(operation_schema(action, "input"), completed)


@pytest.mark.parametrize("row", ROWS)
def test_plan_next_step(row: Row) -> None:
    """#81: hand off only a patch proposal or a schema-compatible next-operation input."""
    from content_gen.pipelines.revision.routing import RoutingError, plan_next_step

    feedback = replace(FEEDBACK, gate=row.gate)
    routing = {**ROUTING, **row.routing}
    patch: dict[str, object] | None = (
        {"layer_id": "layer_headline", "set": {"font_size": 64}} if row.with_patch else None
    )
    if row.action is None:
        with pytest.raises(RoutingError):
            plan_next_step(feedback, routing, patch)
        return

    step = plan_next_step(feedback, routing, patch)
    assert step.action == row.action
    assert step.app_fills == row.app_fills
    if row.action == "apply_patch":
        assert step.input is None
        assert step.property_patch == {"layer_id": "layer_headline", "set": {"font_size": 64}}
        assert step.property_patch is not patch
    else:
        assert step.property_patch is None
        assert row.input is not None
        assert step.input is not None
        assert step.input == {**row.input, "language": feedback.language}
        validate_completed_input(step.action, step.input, step.app_fills)
