"""Decision #29: validate a route and resolve its changes against one listed layer."""

import re
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING

from jsonschema import Draft202012Validator

from content_gen.contracts.boundary import contract_registry
from content_gen.prompts.blocks.core import mapping, records

if TYPE_CHECKING:
    from .r1_feedback import FeedbackInput


class PatchError(ValueError):
    """The proposed change cannot be safely resolved on this layer."""


_PATCH = Draft202012Validator(
    {
        "$ref": "https://elcode.dev/contracts/content/0.1.0/operations/interpret_feedback.result.schema.json#/$defs/property_patch"
    },
    registry=contract_registry(),
)
_PROPS = {
    "text": {"font_size", "colour", "align", "opacity"},
    "image": {"opacity"},
    "shape": {"fill", "opacity"},
}
_BOX = {"x", "y", "w", "h"}


def routing_errors(routing: Mapping[str, object], inp: "FeedbackInput") -> list[str]:
    target, role = routing["target"], routing["layer_role"]
    question = routing["clarifying_question"]
    changes = records(routing["changes"])
    errors = []
    if (target == "ambiguous") != (question is not None):
        errors.append("Only ambiguous routes must ask a question")
    if isinstance(question, str) and (
        not question.rstrip().endswith("?")
        or question.count("?") != 1
        or len(question.split()) > 20
    ):
        errors.append("Ask one question of at most 20 words ending in ?")
    confidence = routing["confidence"]
    if isinstance(confidence, (int, float)) and confidence < 0.5 and target != "ambiguous":
        errors.append("Low confidence requires an ambiguous route")
    if target in ("parameter", "background") and inp.gate != "canvas":
        errors.append("This target requires the canvas gate")
    if (target == "parameter") != bool(changes):
        errors.append("Only parameter routes must specify changes")
    if target == "parameter" and role is None:
        errors.append("A parameter change requires a layer role")
    if role is not None:
        if target in ("caption", "ambiguous"):
            errors.append("This target cannot specify a layer role")
        if inp.gate == "canvas":
            matches = sum(row["role"] == role for row in inp.design_summary)
            if matches != 1 and not (target == "background" and matches == 0):
                errors.append("Layer role does not identify a single listed layer")
    if inp.remember_ticked and routing["scope"] != "remember":
        errors.append("Remember was requested")
    if routing["scope"] == "remember" and routing["rule_candidate"] is None:
        errors.append("Remember requires a rule candidate")
    if len({row["attribute"] for row in changes}) != len(changes):
        errors.append("Duplicate property change")
    return errors


def _number(value: object, attribute: str) -> Decimal:
    if not isinstance(value, (str, int, float)):
        raise PatchError("Missing numeric value")
    text = str(value).strip()
    percent = attribute == "opacity" and text.endswith("%")
    if percent:
        text = text[:-1].rstrip()
    elif attribute != "opacity":
        text = text.removesuffix("px").rstrip()
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", text):
        raise PatchError("Expected a numeric property value")
    number = Decimal(text)
    # Bound conversion to JSON-representable, finite numbers before integer rounding.
    if number.adjusted() > 308:
        raise PatchError("Numeric value is too large")
    return number / 100 if percent else number


def _value(attribute: str, change: Mapping[str, object], current: object) -> str | int | float:
    direction, value = change.get("direction"), change.get("value")
    if attribute in {"colour", "fill", "align"}:
        if direction != "set" or not isinstance(value, str):
            raise PatchError("This property needs an explicit set value")
        if attribute == "align" and value in {"left", "center", "right"}:
            return value
        if attribute != "align" and re.fullmatch(r"#[a-fA-F0-9]{6}", value):
            return value.upper()
        raise PatchError("Invalid colour or alignment")

    if direction == "set":
        number = _number(value, attribute)
        if attribute == "opacity" and not 0 <= number <= 1:
            raise PatchError("Set opacity must be between zero and one")
    elif direction in ("increase", "decrease"):
        number = _number(current, attribute)
        increase = direction == "increase"
        if value is None and attribute in {"font_size", "w", "h"}:
            factor = Decimal("1.15" if attribute == "font_size" else "1.1")
            number = number * factor if increase else number / factor
        else:
            delta = (
                _number(value, attribute)
                if value is not None
                else Decimal("0.15" if attribute == "opacity" else "40")
            )
            if delta < 0:
                raise PatchError("Change amount cannot be negative")
            number = number + delta if increase else number - delta
            if attribute == "opacity" and value is None:
                number = number.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    else:
        raise PatchError("Unknown change direction")
    if attribute == "opacity":
        return float(max(Decimal(0), min(Decimal(1), number)))
    rounded = int(number.to_integral_value(rounding=ROUND_HALF_UP))
    if attribute in {"x", "y"}:
        return max(0, min(1079 if attribute == "x" else 1349, rounded))
    return max(1, rounded)


def resolve_patch(
    routing: Mapping[str, object], design_summary: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    role = routing.get("layer_role")
    rows = [row for row in design_summary if row.get("role") == role]
    if role is None or len(rows) != 1:
        raise PatchError("Patch must address exactly one layer")
    row = rows[0]
    props, bbox = mapping(row.get("props")), mapping(row.get("bbox"))
    kind = str(row.get("type"))
    if kind not in _PROPS:
        raise PatchError("Unknown layer type")
    values: dict[str, str | int | float] = {}
    for change in records(routing.get("changes")):
        key = str(change.get("attribute"))
        if key == "scrim_opacity" and role == "scrim":
            key = "opacity"
        if key in values:
            raise PatchError("Duplicate patch property")
        if key in _BOX:
            if not _BOX.issubset(bbox):
                raise PatchError("Geometry change needs a bounding box")
            current = bbox[key]
        elif key in _PROPS[kind]:
            current = props.get(key)
        else:
            raise PatchError("Property not available on this layer type")
        values[key] = _value(key, change, current)
    # Apply size limits after positions, independent of the order of changes.
    for size, origin, limit in (("w", "x", 1080), ("h", "y", 1350)):
        if size in values:
            pos = values.get(origin, bbox[origin])
            if not isinstance(pos, int):
                raise PatchError("Invalid bbox origin")
            values[size] = min(int(values[size]), limit - pos)
    patch = {"layer_id": row.get("layer_id"), "set": values}
    if not _PATCH.is_valid(patch):
        raise PatchError("Invalid property patch")
    return patch


def fallback_routing(comment: str) -> dict[str, object]:
    return {
        "scope": "this_post",
        "target": "ambiguous",
        "layer_role": None,
        "changes": [],
        "constraint_text": " ".join(comment.split())[:200],
        "rule_candidate": None,
        "polarity": "fix",
        "confidence": 0.0,
        "clarifying_question": "Which part of the post should change, and how?",
        "remember": False,
    }
