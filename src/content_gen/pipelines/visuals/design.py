"""Shared design shape and service invariants for editable layer lists."""

import json
import re
from collections.abc import Mapping
from hashlib import sha256
from typing import cast

from content_gen.agents.v2_checks import cutout_photo, cutout_photo_rejection
from content_gen.contracts import ContractViolation
from content_gen.contracts.generated.internal.poster_template_schema import Bbox
from content_gen.contracts.shared import validate_shared
from content_gen.operations.snapshot import image_asset_conflicts
from content_gen.prompts.blocks.core import mapping, records, sequence

VISUAL_RESULT_SCHEMA = "schemas/operations/generate_visual_draft.result.schema.json"


def design_box(value: object) -> Bbox:
    """Read a validated design bbox, which may extend past the template artboard."""
    box = mapping(value)
    return Bbox.model_construct(
        x=cast(int, box["x"]), y=cast(int, box["y"]), w=cast(int, box["w"]), h=cast(int, box["h"])
    )


def font_weights(token: Mapping[str, object]) -> list[object]:
    """Use normal weight when a brand font token supplies only its family and role."""
    return sequence(token["weights"]) if "weights" in token else [400]


def generated_prefix(brand_id: str, operation_id: str) -> str:
    return f"generated/{brand_id}/{operation_id}"


def cutout_prefix(brand_id: str) -> str:
    return generated_prefix(brand_id, "cutouts")


def cutout_cache_id(brand_id: str, photo_id: str, source_revision_id: str) -> str:
    identity = (brand_id, photo_id, source_revision_id)
    return sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()


def is_cutout_mask_key(key: str, brand_prefix: str) -> bool:
    prefix = brand_prefix + "/"
    if not key.startswith(prefix):
        return False
    path = key.removeprefix(prefix)
    return (
        re.fullmatch(r"[0-9a-f]{64}/matte/.+", path) is not None
        and "\\" not in path
        and not any(part in {"", ".", ".."} for part in path.split("/"))
    )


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
            if role == "cutout":
                continue  # Checked against the pinned design by retain_eligible_cutouts.
            allowed = images.get(role)
            asset = props["asset_id"]
            if allowed is not None and asset not in allowed:
                return False
            if "mask_asset_id" in props and (role, asset, props["mask_asset_id"]) not in masks:
                return False
        if (
            layer["type"] == "text"
            and "font_asset_id" in props
            and props["font_asset_id"] not in fonts
        ):
            return False
    return True


def retain_eligible_cutouts(
    layers: list[Mapping[str, object]], snapshot: Mapping[str, object]
) -> tuple[list[Mapping[str, object]], list[str]]:
    """Retain the app's pinned masks while their source photos are still eligible."""
    kept: list[Mapping[str, object]] = []
    warnings: list[str] = []
    for layer in layers:
        if layer["role"] == "cutout":
            props = mapping(layer["props"])
            photo = cutout_photo(snapshot, props.get("asset_id"))
            reason = cutout_photo_rejection(photo)
            mask = props.get("mask_asset_id")
            if reason is None:
                if not isinstance(mask, str):
                    reason = "mask_missing"
                elif image_asset_conflicts(snapshot, mask):
                    reason = "mask_out_of_scope"
            if reason is not None:
                warnings.append(f"cutout_removed:{reason}")
                continue
        kept.append(layer)
    return kept, warnings


def without_text_lines(layers: list[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """Drop cached line breaks so the browser lays out the submitted text."""
    return [
        {
            **layer,
            "props": {
                key: value for key, value in mapping(layer["props"]).items() if key != "lines"
            },
        }
        if layer["type"] == "text" and "lines" in mapping(layer["props"])
        else layer
        for layer in layers
    ]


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
