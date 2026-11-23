"""Plan the cheapest next step for an R1 proposal without applying it."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, cast

from content_gen.agents.r1_feedback import FeedbackInput
from content_gen.prompts.blocks.core import mapping

CLARIFY_THRESHOLD = 0.5
_DEFAULT_QUESTION = "Which part of the post should change, and how?"


@dataclass(frozen=True)
class NextStep:
    action: Literal[
        "apply_patch",
        "content.rewrite_caption_field",
        "content.generate_captions",
        "content.regenerate_background",
        "content.clarify",
    ]
    input: dict[str, object] | None
    app_fills: tuple[str, ...]
    property_patch: dict[str, object] | None


class RoutingError(ValueError):
    """The route cannot be planned against this feedback input."""


def _layer_text(row: Mapping[str, object]) -> str:
    text = mapping(row["props"]).get("text")
    if not isinstance(text, str) or not text:
        raise RoutingError("The layer has no text")
    return text


def _summary_line(row: Mapping[str, object]) -> str:
    role, kind = row["role"], row["type"]
    if kind == "text":
        return f"{role}: {_layer_text(row)}"
    return f"{role} ({kind})"


def _clarify(feedback: FeedbackInput, question: object) -> NextStep:
    context = {"comment": feedback.comment}
    if feedback.gate == "canvas" and feedback.design_summary:
        context["design_summary"] = "\n".join(_summary_line(row) for row in feedback.design_summary)
    payload = {
        "ambiguity": _DEFAULT_QUESTION if question is None else question,
        "context": context,
        "language": feedback.language,
    }
    return NextStep("content.clarify", payload, (), None)


def _rewrite_field(feedback: FeedbackInput, role: object, constraint: object) -> NextStep:
    payload: dict[str, object] = {
        "comment": constraint,
        "caption": feedback.caption,
        "language": feedback.language,
    }
    if feedback.gate == "caption":
        payload.update(target_kind="caption", field_role="cta" if role == "cta" else "hook")
        return NextStep(
            "content.rewrite_caption_field",
            payload,
            ("current_text", "max_chars", "snapshot"),
            None,
        )

    if role not in ("headline", "subhead", "cta", "tag"):
        raise RoutingError("The canvas role is not a rewritable text field")
    matches = [row for row in feedback.design_summary if row["role"] == role]
    if len(matches) != 1:
        raise RoutingError("The canvas role must identify exactly one layer")
    (row,) = matches
    payload.update(
        target_kind="layer",
        field_role=role,
        layer_id=row["layer_id"],
        current_text=_layer_text(row),
    )
    return NextStep("content.rewrite_caption_field", payload, ("max_chars", "snapshot"), None)


def plan_next_step(
    feedback: FeedbackInput,
    routing: Mapping[str, object],
    property_patch: Mapping[str, object] | None,
) -> NextStep:
    """Map a validated R1 proposal to an app action and the input fields it still needs."""
    target = routing["target"]
    if target == "ambiguous" or cast(float, routing["confidence"]) < CLARIFY_THRESHOLD:
        return _clarify(feedback, routing["clarifying_question"])
    if target == "parameter":
        if property_patch is None:
            raise RoutingError("A parameter route requires a property patch")
        return NextStep("apply_patch", None, (), deepcopy(dict(property_patch)))
    if target == "text_field":
        return _rewrite_field(feedback, routing["layer_role"], routing["constraint_text"])
    if target == "caption":
        return NextStep(
            "content.generate_captions",
            {"revision_instructions": routing["constraint_text"], "language": feedback.language},
            ("brief", "previous_candidates", "snapshot"),
            None,
        )
    if target == "background":
        if feedback.gate != "canvas":
            raise RoutingError("A background route requires the canvas gate")
        return NextStep(
            "content.regenerate_background",
            {"constraint_text": routing["constraint_text"], "language": feedback.language},
            ("design_document", "snapshot"),
            None,
        )
    raise RoutingError(f"Unknown routing target: {target!r}")
