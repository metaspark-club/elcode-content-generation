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


def cutout_prefix(brand_id: str) -> str:
    return generated_prefix(brand_id, "cutouts")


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
    photo_rows = records(candidates.get("photos"))
    photos = {photo["asset_id"] for photo in photo_rows}
    photos.update(sequence(fields.get("s6.photo_library")))
    logo_rows = (*records(candidates.get("logos")), *records(fields.get("s6.logos")))
    images = {"logo": {logo["asset_id"] for logo in logo_rows}, "photo": photos}
    cutout_photos = {
        row["asset_id"]: row for row in photo_rows if row.get("brand_id") == snapshot["brand_id"]
    }
    masks = {
        (role, row["asset_id"], row["mask_asset_id"])
        for role, rows in (("photo", photo_rows), ("logo", logo_rows))
        for row in rows
        if "mask_asset_id" in row
    }
    fonts = {font.get("asset_id") for font in records(fields.get("s6.fonts"))}
    for layer in layers[1:]:
        props = mapping(layer["props"])
        if layer["type"] == "image":
            role = str(layer["role"])
            allowed = images.get(role)
            asset = props["asset_id"]
            if allowed is not None and asset not in allowed:
                return False
            if role == "cutout":
                photo = cutout_photos.get(asset)
                mask = props.get("mask_asset_id")
                if photo is None or not isinstance(mask, str):
                    return False
                if photo.get("mask_asset_id") != mask:
                    return False
            elif "mask_asset_id" in props and (role, asset, props["mask_asset_id"]) not in masks:
                return False
        if (
            layer["type"] == "text"
            and "font_asset_id" in props
            and props["font_asset_id"] not in fonts
        ):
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
