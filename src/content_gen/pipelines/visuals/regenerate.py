"""Regenerate the background of an existing editable poster (#78)."""

from collections.abc import Mapping
from copy import deepcopy
from typing import cast

from content_gen.agents.v1_art_director import ArtDirectionInput
from content_gen.prompts.blocks.core import mapping, records, sequence, strings

from .background import art_direction, generate_background
from .composer import GeneratedBackground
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


def _check_existing_assets(layers: list[Mapping[str, object]], run: VisualRun) -> None:
    # The app owns the pinned design and its previously generated background. Check
    # brand-library layers against the snapshot; never resolve the old background key.
    candidates = mapping(run.snapshot.get("retrieval_candidates"))
    fields = mapping(run.snapshot.get("fields"))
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
            raise VisualInputError("Design photo or logo is outside the snapshot scope")


def _replace_layer(
    request: RegenerateRequest,
    layers: list[Mapping[str, object]],
    canvas: Mapping[str, object],
    background: GeneratedBackground,
    bundle_version: object,
) -> dict[str, object]:
    replacement: dict[str, object] = {
        "id": layers[0]["id"],
        "type": "image",
        "role": "background",
        "bbox": {"x": 0, "y": 0, "w": canvas["w"], "h": canvas["h"]},
        "props": {"asset_id": background.asset_id, "fit": "cover", "opacity": 1},
        "last_changed_by": "ai",
        "provenance": {
            "node": "image",
            "model": background.model,
            "seed": background.seed,
            "prompt": background.prompt_ref,
            "bundle_version": bundle_version,
        },
    }
    edited = {**request.document, "layers": [replacement, *deepcopy(layers[1:])]}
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
    _check_existing_assets(layers, run)
    caption, poster = _rebuild_copy(layers)
    inp = ArtDirectionInput(
        caption,
        poster,
        None,
        None,
        "generate",
        template.template_id,
        request.constraint,
        request.language,
    )
    bg = await generate_background(run, inp, await art_direction(run, inp))

    await run.stage("compose")
    document = dict(request.document)
    if isinstance(bg.choice, GeneratedBackground):
        document = _replace_layer(
            request, layers, canvas, bg.choice, run.snapshot["package_version"]
        )
    await run.stage("qa")
    direction = bg.direction.output
    warnings = strings(direction["warnings"])
    if bg.fallback_used:
        warnings.append("A new background could not be generated; the current background was kept.")
    else:
        report = check_design(
            document,
            template,
            run.snapshot,
            metrics=run.deps.metrics,
            image_tones=bg.image_tones(document),
        )
        warnings.extend(issue.message for issue in report.issues)
    await run.checkpoint()
    return VisualResult(
        output={
            "design_document": document,
            "background_fallback_used": bg.fallback_used,
            "generated_assets": bg.assets_for(document),
        },
        warnings=tuple(warnings),
        needs_input=tuple(strings(direction["needs_input"])),
        injection_suspected=bg.direction.injection_suspected,
    )
