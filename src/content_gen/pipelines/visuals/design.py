"""Shared design shape and service invariants for editable layer lists."""

import json
from collections.abc import Mapping

from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import validate_shared
from content_gen.prompts.blocks.core import mapping, records

VISUAL_RESULT_SCHEMA = "schemas/operations/generate_visual_draft.result.schema.json"


def validate_design(document: object) -> None:
    validate_shared("design-document", document)
    layers = records(mapping(document)["layers"])
    if layers[0]["role"] != "background" or sum(row["role"] == "background" for row in layers) != 1:
        raise ContractViolation(
            "design-document", [("$.layers", "Exactly one background must be first")]
        )
    if len({row["id"] for row in layers}) != len(layers):
        raise ContractViolation("design-document", [("$.layers", "Layer IDs must be unique")])


def validate_background_update(before: Mapping[str, object], after: Mapping[str, object]) -> None:
    original_layers = records(before.get("layers"))
    updated_layers = records(after["layers"])
    if (
        not original_layers
        or original_layers[0]["id"] != updated_layers[0]["id"]
        or json.dumps(
            {**after, "layers": [original_layers[0], *updated_layers[1:]]}, sort_keys=True
        )
        != json.dumps(before, sort_keys=True)
    ):
        raise ContractViolation(
            "content-regenerate-background-output",
            [("$.design_document", "Only the original background layer may change")],
        )
