"""Regenerate the background of an existing editable poster (#78)."""

from collections.abc import Mapping
from copy import deepcopy
from typing import cast

from content_gen.agents.v1_art_director import ArtDirectionInput, ExistingCutout
from content_gen.contracts.generated.internal.poster_template_schema import Bbox, PhotoSlot
from content_gen.prompts.blocks.core import mapping, records, strings

from .background import art_direction, generate_background
from .composer import GeneratedBackground
from .design import existing_library_assets_in_scope, retain_eligible_cutouts, without_text_lines
from .qa import check_design
from .state import RegenerateRequest, VisualInputError, VisualOutputError, VisualResult, VisualRun
from .templates import TemplateNotFound, default_catalogue

REGENERATE_STAGES = ("art_director", "image_generation", "vision_critic", "compose", "qa")
_ROLES = ("headline", "subhead", "cta", "tag")


def _rebuild_copy(layers: list[Mapping[str, object]]) -> tuple[str, dict[str, object]]:
    slots: dict[object, object] = dict.fromkeys(_ROLES)
    lines: list[str] = []
    for layer in layers:
        role = layer["role"]
        if layer["type"] != "text" or role not in _ROLES:
            continue
        text = cast(str, mapping(layer["props"])["text"])
        if slots[role] is not None or not text.strip():
            raise VisualInputError("Design requires one nonblank text layer per filled poster slot")
        slots[role] = {
            "text": text,
            "source_span": text,
            "modified": False,
            "meaning_risk": "none",
            "review_required": False,
        }
        lines.append(text)
    if not lines:
        raise VisualInputError("Design has no poster text")
    return "\n".join(lines), {
        "slots": slots,
        "total_words": sum(len(line.split()) for line in lines),
        "meaning_risk": "none",
        "notes": "Rebuilt from the current design.",
    }


def _replace_layer(
    document: Mapping[str, object],
    layers: list[Mapping[str, object]],
    canvas: Mapping[str, object],
    background: GeneratedBackground,
    bundle_version: object,
    photo_slot: PhotoSlot | None,
) -> dict[str, object]:
    slot_box = photo_slot.bbox.model_dump() if photo_slot else None
    keep_slot = photo_slot is not None and layers[0]["bbox"] == slot_box
    replacement: dict[str, object] = {
        "id": layers[0]["id"],
        "type": "image",
        "role": "background",
        "bbox": slot_box if keep_slot else {"x": 0, "y": 0, "w": canvas["w"], "h": canvas["h"]},
        "props": {
            "asset_id": background.asset_id,
            "fit": photo_slot.fit if photo_slot and keep_slot else "cover",
            "opacity": 1,
        },
        "last_changed_by": "ai",
        "provenance": {
            "node": "image",
            "model": background.model,
            "seed": background.seed,
            "prompt": background.prompt_ref,
            "bundle_version": bundle_version,
        },
    }
    edited = {**document, "layers": [replacement, *deepcopy(layers[1:])]}
    if records(edited["layers"])[1:] != layers[1:]:
        raise VisualOutputError("Background replacement changed a non-background layer")
    return edited


async def run_regenerate(request: RegenerateRequest, run: VisualRun) -> VisualResult:
    canvas = mapping(request.document["canvas"])
    try:
        template = default_catalogue().get(str(canvas["template"]))
    except TemplateNotFound as exc:
        raise VisualInputError("Unknown design template") from exc
    layers = records(request.document["layers"])
    if (
        not layers
        or layers[0].get("role") != "background"
        or len({layer["id"] for layer in layers}) != len(layers)
    ):
        raise VisualInputError("Design requires a first background layer and unique layer IDs")
    if not existing_library_assets_in_scope(layers, run.snapshot):
        raise VisualInputError("Design asset is outside the snapshot scope")
    layers, warnings = retain_eligible_cutouts(without_text_lines(layers), run.snapshot)
    caption, poster = _rebuild_copy(layers)
    cutout = next((layer for layer in layers if layer["role"] == "cutout"), None)
    existing_cutout = (
        ExistingCutout(
            Bbox.model_validate(cutout["bbox"]),
            " ".join(str(mapping(cutout["props"]).get("alt", "Brand photo")).split()[:25]),
        )
        if cutout is not None
        else None
    )
    inp = ArtDirectionInput(
        caption,
        poster,
        None,
        None,
        "generate",
        template.template_id,
        request.constraint,
        request.language,
        existing_cutout=existing_cutout,
    )
    bg = await generate_background(run, inp, await art_direction(run, inp))

    await run.stage("compose")
    document = {**request.document, "layers": layers}
    if isinstance(bg.choice, GeneratedBackground):
        document = _replace_layer(
            document,
            layers,
            canvas,
            bg.choice,
            run.snapshot["package_version"],
            template.photo_slot,
        )
    await run.stage("qa")
    direction = bg.direction.output
    warnings.extend(strings(direction["warnings"]))
    if bg.fallback_used:
        warnings.append("A new background could not be generated; the current background was kept.")
    else:
        images = await bg.image_bytes(run)
        await run.checkpoint()
        report = check_design(
            document,
            template,
            run.snapshot,
            metrics=run.deps.metrics,
            image_tones=bg.image_tones(document),
            image_bytes=images,
        )
        warnings.extend(issue.message for issue in report.issues)
    await run.checkpoint()
    return VisualResult(
        output={
            "design_document": document,
            "background_fallback_used": bg.fallback_used,
            "background_candidates": bg.candidates,
            "generated_assets": bg.assets_for(document),
        },
        warnings=tuple(warnings),
        needs_input=tuple(strings(direction["needs_input"])),
        injection_suspected=bg.direction.injection_suspected,
    )
