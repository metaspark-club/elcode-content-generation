"""Recheck a completed visual proposal against its submitted caption, design and assets."""

from collections.abc import Mapping
from typing import Never

from pydantic import ValidationError

from content_gen.agents.v0_checks import finalize, poster_word_cap, slot_errors
from content_gen.agents.v2_checks import cutout_photo, cutout_photo_rejection, hard_reject
from content_gen.agents.v3_checks import passing_score
from content_gen.contracts import ContractViolation, validate_payload
from content_gen.contracts.generated.internal.poster_template_schema import Bbox, PosterTemplate
from content_gen.contracts.generated.internal.v0_poster_copy_output_schema import (
    V0PosterCopyPlannerModelOutput,
)
from content_gen.contracts.generated.operations.generate_visual_draft_result_schema import (
    V3VisionScore,
)
from content_gen.operations.snapshot import image_asset_conflicts
from content_gen.pipelines.visuals.design import (
    VISUAL_RESULT_SCHEMA,
    asset_id,
    cutout_prefix,
    existing_library_assets_in_scope,
    generated_prefix,
    is_cutout_mask_key,
    retain_eligible_cutouts,
    validate_background_update,
    validate_design,
    without_text_lines,
)
from content_gen.pipelines.visuals.templates import (
    boxes_intersect,
    default_catalogue,
    supports_background_mode,
)
from content_gen.prompts.blocks.core import mapping, records, strings

from .composer import decoration_paint, layout_palette, overlay_paint
from .design import design_box
from .template_contrast import text_treatment
from .text_layout import MIN_FONT_SIZE, text_box


def _reject(path: str, message: str) -> Never:
    raise ContractViolation("operation-result", [(f"$.output.{path}", message)])


def _validate_poster(
    poster: Mapping[str, object],
    document: Mapping[str, object],
    data: Mapping[str, object],
    snapshot: Mapping[str, object],
) -> PosterTemplate:
    validate_payload(VISUAL_RESULT_SCHEMA, poster, definition="v0_poster_copy")
    approved = mapping(data["approved_caption"])
    if document["post_id"] != approved["post_id"]:
        _reject("design_document.post_id", "Design must belong to the submitted post")
    template_id = str(mapping(document["canvas"])["template"])
    template = default_catalogue().templates.get(template_id)
    if template is None or data.get("template_preference") not in (None, template_id):
        _reject("design_document.canvas.template", "Design must use a valid submitted template")
    if not supports_background_mode(template, str(data["background_mode"])):
        _reject("design_document.canvas.template", "Template must support the requested mode")

    slots = mapping(poster["slots"])
    # The published slots add review_required to the V0 shape. Notes can also
    # contain the service's appended injection warning and do not affect the checks.
    raw_slots = {
        role: {key: value for key, value in mapping(slot).items() if key != "review_required"}
        if slot is not None
        else None
        for role, slot in slots.items()
    }
    try:
        draft = V0PosterCopyPlannerModelOutput.model_validate(
            {**poster, "slots": raw_slots, "notes": ""}
        )
    except ValidationError:
        _reject("poster_copy", "Poster slots must conform to the V0 output")
    caption = str(approved["caption"])
    if errors := slot_errors(draft, caption, template, poster_word_cap(template, snapshot)):
        _reject("poster_copy.slots", errors[0])
    if {**finalize(draft, caption), "notes": poster["notes"]} != poster:
        _reject("poster_copy", "Word count, modification and review flags must match the poster")

    expected = {role: mapping(slot)["text"] for role, slot in slots.items() if slot is not None}
    actual = [
        (str(layer["role"]), mapping(layer["props"])["text"])
        for layer in records(document["layers"])
        if layer["type"] == "text"
    ]
    if len(actual) != len(expected) or dict(actual) != expected:
        _reject("design_document.layers", "Rendered text must match the checked poster slots")
    return template


def _validate_library_layers(
    layers: list[Mapping[str, object]], snapshot: Mapping[str, object]
) -> None:
    candidates = mapping(snapshot.get("retrieval_candidates"))
    photos = {
        row["asset_id"]: row for row in records(candidates.get("photos")) if not hard_reject(row)
    }
    logos = {row["asset_id"]: row for row in records(candidates.get("logos"))}
    fonts = {
        row.get("asset_id") for row in records(mapping(snapshot.get("fields")).get("s6.fonts"))
    }
    for layer in layers:
        props = mapping(layer["props"])
        if layer["role"] == "cutout":
            continue
        if layer["type"] == "image":
            pool = logos if layer["role"] == "logo" else photos
            candidate = pool.get(props["asset_id"])
            if candidate is None:
                _reject("design_document.layers", "Image must reference an eligible snapshot asset")
            if "mask_asset_id" in props and props["mask_asset_id"] != candidate.get(
                "mask_asset_id"
            ):
                _reject("design_document.layers", "Mask must belong to the selected image")
        if "font_asset_id" in props and props["font_asset_id"] not in fonts:
            _reject("design_document.layers", "Font must come from the snapshot")


def _validate_layout(
    layers: list[Mapping[str, object]], template: PosterTemplate, snapshot: Mapping[str, object]
) -> None:
    path = "design_document.layers"
    by_id = {layer["id"]: layer for layer in layers}
    background = layers[0]
    photos = [layer for layer in layers if layer["role"] == "photo"]
    logos = [layer for layer in layers if layer["role"] == "logo"]
    if (
        len(logos) != 1
        or logos[0]["bbox"] != template.logo_zone.bbox.model_dump()
        or mapping(logos[0]["props"]).get("fit") != "contain"
    ):
        _reject(path, "Logo must use the template logo zone")
    base = {"x": 0, "y": 0, "w": template.canvas.w, "h": template.canvas.h}
    background_fit = "cover"
    photo_slot = template.photo_slot
    if photo_slot is not None and background["type"] == "image" and not photos:
        base, background_fit = photo_slot.bbox.model_dump(), photo_slot.fit
    if background["bbox"] != base or (
        background["type"] == "image" and mapping(background["props"]).get("fit") != background_fit
    ):
        _reject(path, "Background must use the canvas or the template photo slot")
    if photos and (
        photo_slot is None
        or len(photos) != 1
        or photos[0]["bbox"] != photo_slot.bbox.model_dump()
        or mapping(photos[0]["props"]).get("fit") != photo_slot.fit
    ):
        _reject(path, "Photo must use the template photo slot")

    palette = layout_palette(mapping(snapshot.get("fields")))
    default_background = (
        str(mapping(background["props"])["fill"]) if background["type"] == "shape" else "#FFFFFF"
    )
    index = 1 + len(photos) + sum(layer["role"] == "cutout" for layer in layers)
    overlay = overlay_paint(template, palette, default_background)
    if overlay is not None:
        box, overlay_props = overlay
        if index >= len(layers) or any(
            layers[index].get(key) != value
            for key, value in {
                "id": "layer_layout_scrim",
                "role": "scrim",
                "type": "shape",
                "bbox": box.model_dump(),
                "props": overlay_props,
            }.items()
        ):
            _reject(path, "Scrim or panel must match the template overlay")
        index += 1
    decorations = decoration_paint(template, palette, default_background)
    decoration_ids = {identifier for identifier, _, _ in decorations}
    for identifier, box, decoration_props in decorations:
        if (
            index >= len(layers)
            or any(
                layers[index].get(key) != value
                for key, value in {
                    "id": identifier,
                    "role": "decoration",
                    "type": "shape",
                    "bbox": box.model_dump(),
                    "props": decoration_props,
                }.items()
            )
            or any(layers[index].get(key) for key in ("hidden", "rotation", "shadow"))
        ):
            _reject(path, "Decorations must match the template in drawing order")
        index += 1
    if photos and layers[1] != photos[0]:
        _reject(path, "Photo must sit immediately above the background")

    texts = {layer["role"]: layer for layer in layers if layer["type"] == "text"}
    for slot in template.text_slots:
        if (layer := texts.get(slot.role)) is None:
            continue
        props = mapping(layer["props"])
        size = props.get("font_size")
        text_index = layers.index(layer)
        if (
            layer["id"] != f"layer_{slot.role}"
            or text_index < index
            or any(layer.get(key) for key in ("hidden", "rotation"))
            or props["opacity"] != 1
            or not isinstance(size, int | float)
            or not max(MIN_FONT_SIZE, slot.font_size_min) <= size <= slot.font_size_max
            or any(
                props.get(key) != value
                for key, value in {
                    "align": slot.align,
                    "valign": slot.valign,
                    "line_height": slot.line_height,
                    "autofit": True,
                    "italic": slot.italic,
                    "text_case": slot.case,
                    "letter_spacing": slot.letter_spacing,
                }.items()
            )
            or (slot.weight is not None and props.get("font_weight") != slot.weight)
        ):
            _reject(path, "Text must use the template slot typography")
        backing_id = f"layer_layout_backing_{slot.role}"
        backing = by_id.get(backing_id)
        backing_index = text_index if backing is None else layers.index(backing)
        expected_backing = None
        if slot.colour_role or slot.backing_colour_role:
            colour, expected_backing = text_treatment(
                slot,
                layers[:backing_index],
                palette,
                default_background,
            )
            if props["colour"] != colour or (backing is None) != (expected_backing is None):
                _reject(path, "Text colour and backing must follow the template contrast treatment")
        if layer["bbox"] != text_box(slot.bbox, backed=expected_backing is not None).model_dump():
            _reject(path, "Text must use the template slot bounds")
        if backing is not None:
            accent_id = f"{backing_id}_accent"
            accent = by_id.get(accent_id)
            accent_fill = palette.get(slot.backing_colour_role or "")
            expect_accent = bool(accent_fill and accent_fill != expected_backing)
            backing_box = design_box(backing["bbox"])
            if (
                expected_backing is None
                or backing_index < index
                or text_index - backing_index != 1 + int(expect_accent)
                or not (
                    slot.bbox.x <= backing_box.x
                    and backing_box.x + backing_box.w
                    <= slot.bbox.x + slot.bbox.w + int(slot.align == "center")
                    and slot.bbox.y <= backing_box.y
                    and backing_box.y + backing_box.h <= slot.bbox.y + slot.bbox.h
                )
                or not _is_backing(backing, expected_backing)
            ):
                _reject(path, "Text backing must sit directly behind its text")
            decoration_ids.add(backing_id)
            if expect_accent:
                if (
                    accent is None
                    or accent_fill is None
                    or layers[backing_index + 1] != accent
                    or not _is_backing(accent, accent_fill)
                    or accent["bbox"] != {**mapping(backing["bbox"]), "w": 6}
                ):
                    _reject(path, "Text backing accent must sit on the backing's left edge")
                decoration_ids.add(accent_id)
    if {layer["id"] for layer in layers if layer["role"] == "decoration"} != decoration_ids:
        _reject(path, "Unexpected decoration in the composed layout")


def _is_backing(layer: Mapping[str, object], fill: str) -> bool:
    return (
        layer["role"] == "decoration"
        and layer["type"] == "shape"
        and not any(layer.get(key) for key in ("hidden", "rotation", "shadow"))
        and layer["props"] == {"kind": "rect", "fill": fill, "opacity": 1}
    )


def _validate_cutout(
    layers: list[Mapping[str, object]],
    template: PosterTemplate,
    snapshot: Mapping[str, object],
    mask: Mapping[str, object] | None,
) -> None:
    subjects = [layer for layer in layers if layer["role"] == "cutout"]
    if not subjects and mask is None:
        return
    if len(subjects) != 1 or layers[1] != subjects[0] or template.cutout_slot is None:
        _reject("design_document.layers", "One cut-out must sit just above the background")
    layer = subjects[0]
    box = Bbox.model_validate(layer["bbox"])
    exclusions = [*(slot.bbox for slot in template.text_slots), template.logo_zone.bbox]
    exclusions.extend(
        Bbox.model_validate(item["bbox"])
        for item in layers
        if item["type"] == "text" or item["role"] == "logo"
    )
    if box != template.cutout_slot.bbox or any(boxes_intersect(box, other) for other in exclusions):
        _reject("design_document.layers", "Cut-out must fit its slot clear of text and logo")

    props = mapping(layer["props"])
    photo = cutout_photo(snapshot, props["asset_id"])
    if photo is None or cutout_photo_rejection(photo):
        _reject("design_document.layers", "Cut-out must reference an eligible photo for this brand")
    alt = props.get("alt")
    if (
        props["fit"] != "contain"
        or props["opacity"] != 1
        or not isinstance(alt, str)
        or not 1 <= len(alt.split()) <= 25
    ):
        _reject(
            "design_document.layers", "Cut-out requires contain fit, opacity 1 and short alt text"
        )
    mask_id = props.get("mask_asset_id")
    if image_asset_conflicts(snapshot, mask_id):
        _reject("design_document.layers", "Cut-out mask is outside the snapshot scope")
    cached = photo.get("mask_asset_id")
    if cached is not None:
        if mask_id != cached or mask is not None:
            _reject("design_document.layers", "Cut-out must reference its linked mask")
    else:
        if mask is None or mask_id != mask["asset_id"]:
            _reject("design_document.layers", "Cut-out must reference its generated mask receipt")
        provenance = mapping(layer["provenance"])
        if (provenance.get("model"), provenance.get("seed")) != (mask["model"], mask["seed"]):
            _reject("generated_assets", "Cut-out provenance must match the mask receipt")


def _generated_receipts(
    output: Mapping[str, object], prefix: str, mask_prefix: str | None
) -> tuple[
    dict[str, Mapping[str, object]],
    dict[str, Mapping[str, object]],
    Mapping[str, object] | None,
]:
    seeds: dict[str, Mapping[str, object]] = {}
    delivered: dict[str, Mapping[str, object]] = {}
    mask = None
    seen: set[str] = set()
    for item in records(output["generated_assets"]):
        identifier, key = str(item["asset_id"]), str(item["s3_key"])
        if identifier != asset_id(key) or identifier in seen:
            _reject(
                "generated_assets", "Generated asset IDs must be unique and derived from their keys"
            )
        seen.add(identifier)
        if mask_prefix is not None and key.startswith(mask_prefix + "/"):
            if mask is not None or item["seed"] != 0 or not is_cutout_mask_key(key, mask_prefix):
                _reject(
                    "generated_assets", "Cut-out requires one matte mask under the brand prefix"
                )
            mask = item
            continue
        folder, _, path = key.removeprefix(prefix + "/").partition("/")
        if not key.startswith(prefix + "/") or folder not in {"bg0", "bg1", "final"} or not path:
            _reject("generated_assets", "Image key must be inside this operation's output prefix")
        if folder == "final":
            delivered[identifier] = item
        else:
            seeds[identifier] = item
    return seeds, delivered, mask


def _validate_candidates(
    output: Mapping[str, object],
    layer: Mapping[str, object],
    delivered: Mapping[str, Mapping[str, object]],
    *,
    generated: bool,
) -> list[Mapping[str, object]]:
    candidates = strings(output["background_candidates"])
    if not generated:
        if candidates or delivered:
            _reject(
                "background_candidates", "Photo, solid and fallback backgrounds have no candidates"
            )
        return []
    receipt_ids = {item["asset_id"] for item in records(output["generated_assets"])}
    if not set(candidates) <= receipt_ids:
        _reject("background_candidates", "Every candidate must appear in generated assets")
    if not candidates or candidates[0] != mapping(layer["props"]).get("asset_id"):
        _reject("background_candidates", "The first candidate must be the design background")
    if set(candidates) != delivered.keys():
        _reject("background_candidates", "Candidates must match the delivered background receipts")
    ranked = [delivered[identifier] for identifier in candidates]
    if any((item["width"], item["height"]) != (1080, 1350) for item in ranked):
        _reject("generated_assets", "Every candidate must be an upscaled 1080 by 1350 image")
    if len({item["seed"] for item in ranked}) != len(ranked):
        _reject("generated_assets", "Candidate images must have distinct seeds")
    _validate_generated_background(layer, ranked[0])
    return ranked


def _validate_generated_background(
    layer: Mapping[str, object], receipt: Mapping[str, object]
) -> None:
    props = mapping(layer["props"])
    if (
        layer["type"] != "image"
        or props.get("asset_id") != receipt["asset_id"]
        or "mask_asset_id" in props
    ):
        _reject("design_document.layers", "Generated background must reference its image receipt")
    provenance = mapping(layer["provenance"])
    if (provenance.get("model"), provenance.get("seed")) != (receipt["model"], receipt["seed"]):
        _reject("generated_assets", "Chosen background must match its upscaled image receipt")


def validate_visual_result(
    operation: str,
    data: Mapping[str, object],
    output: Mapping[str, object],
    snapshot: Mapping[str, object],
    operation_id: str,
) -> None:
    document = mapping(output["design_document"])
    validate_design(document)
    layers = records(document["layers"])
    if layers != without_text_lines(layers):
        _reject("design_document.layers", "Text layers must omit computed line breaks")
    brand_id = str(snapshot["brand_id"])
    seeds, delivered, mask = _generated_receipts(
        output,
        generated_prefix(brand_id, operation_id),
        cutout_prefix(brand_id) if operation == "content.generate_visual_draft" else None,
    )
    fallback = output["background_fallback_used"]
    generated = not fallback and (
        operation == "content.regenerate_background" or data["background_mode"] == "generate"
    )
    candidates = _validate_candidates(output, layers[0], delivered, generated=generated)
    if operation == "content.regenerate_background":
        submitted = mapping(data["design_document"])
        expected, removals = retain_eligible_cutouts(
            without_text_lines(records(submitted["layers"])), snapshot
        )
        validate_background_update({**submitted, "layers": expected}, document)
        if not set(removals) <= set(strings(output["warnings"])):
            _reject("warnings", "Explain why the ineligible cut-out was removed")
        if not existing_library_assets_in_scope(layers, snapshot):
            _reject("design_document.layers", "Design asset is outside the snapshot scope")
        if fallback and layers[0] != records(submitted["layers"])[0]:
            _reject("design_document.layers", "Fallback must retain the submitted background")
        if not fallback:
            template_id = str(mapping(submitted["canvas"])["template"])
            template = default_catalogue().templates.get(template_id)
            if template is not None and (slot := template.photo_slot) is not None:
                slot_box = slot.bbox.model_dump()
                if expected[0]["bbox"] == slot_box and (
                    layers[0]["bbox"] != slot_box or mapping(layers[0]["props"])["fit"] != slot.fit
                ):
                    _reject("design_document.layers", "Regeneration must preserve the photo slot")
        return

    template = _validate_poster(mapping(output["poster_copy"]), document, data, snapshot)
    _validate_cutout(layers, template, snapshot, mask)
    _validate_layout(layers, template, snapshot)
    mode = data["background_mode"]
    mentioned: set[str] = set()
    passing_seeds: dict[object, int] = {}
    for item in records(output["vision_scores"]):
        validate_payload(VISUAL_RESULT_SCHEMA, item["score"], definition="v3_vision_score")
        identifier = str(item["asset_id"])
        if identifier in mentioned or identifier not in seeds:
            _reject("vision_scores", "Each scored image requires its own generated receipt")
        mentioned.add(identifier)
        score = V3VisionScore.model_validate(item["score"])
        if score.pass_:
            if not passing_score(score):
                _reject("vision_scores", "A passing score must satisfy the V3 checks")
            passing_seeds[seeds[identifier]["seed"]] = score.overall

    if mode != "generate" and seeds:
        _reject("generated_assets", "Only generation mode produces generated images")
    if mode == "generate" and not fallback:
        if any(item["seed"] not in passing_seeds for item in candidates):
            _reject("vision_scores", "Every background candidate must correspond to a passing seed")
        scores = [passing_seeds[item["seed"]] for item in candidates]
        if scores != sorted(scores, reverse=True):
            _reject(
                "background_candidates", "Candidates must be ordered by descending vision score"
            )
        _validate_library_layers(layers[1:], snapshot)
    else:
        if mode == "solid" and (fallback or layers[0]["type"] != "shape"):
            _reject("design_document.layers", "Solid mode requires a solid background")
        if mode == "asset" and layers[0]["type"] != ("shape" if fallback else "image"):
            _reject("design_document.layers", "Asset mode requires a photo or the solid fallback")
        _validate_library_layers(layers, snapshot)
    if mentioned != seeds.keys():
        _reject(
            "generated_assets", "Generated receipts must correspond to scored or selected images"
        )
