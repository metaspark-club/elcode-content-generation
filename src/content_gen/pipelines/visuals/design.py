"""Shared design shape and service invariants for editable layer lists."""

import json
from collections.abc import Mapping
from hashlib import sha256

from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import validate_shared
from content_gen.prompts.blocks.core import mapping, records, sequence

VISUAL_RESULT_SCHEMA = "schemas/operations/generate_visual_draft.result.schema.json"


def generated_prefix(brand_id: str, operation_id: str) -> str:
    return f"generated/{brand_id}/{operation_id}"


def asset_id(key: str) -> str:
    return "asset_gen_" + sha256(key.encode()).hexdigest()[:20]


def validate_design(document: object) -> None:
    validate_shared("design-document", document)
    layers = records(mapping(document)["layers"])
    if layers[0]["role"] != "background" or sum(row["role"] == "background" for row in layers) != 1:
        raise ContractViolation(
            "design-document", [("$.layers", "Exactly one background must be first")]
        )
    if len({row["id"] for row in layers}) != len(layers):
        raise ContractViolation("design-document", [("$.layers", "Layer IDs must be unique")])


def existing_library_assets_in_scope(
    layers: list[Mapping[str, object]], snapshot: Mapping[str, object]
) -> bool:
    # The app owns the pinned design and its previously generated background. Check
    # brand-library layers against the snapshot; never resolve the old background key.
    candidates = mapping(snapshot.get("retrieval_candidates"))
    fields = mapping(snapshot.get("fields"))
    photos = {p["asset_id"] for p in records(candidates.get("photos"))}
    photos.update(sequence(fields.get("s6.photo_library")))
    logos = {
        logo["asset_id"]
        for logo in (*records(candidates.get("logos")), *records(fields.get("s6.logos")))
    }
    for layer in layers[1:]:
        if layer["type"] != "image":
            continue
        allowed = {"logo": logos, "photo": photos}.get(str(layer["role"]))
        if allowed is not None and mapping(layer["props"])["asset_id"] not in allowed:
            return False
    return True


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
