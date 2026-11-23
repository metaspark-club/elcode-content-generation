"""Prepare the approved foreground mask before generating a background (#95)."""

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import cast

from content_gen.agents.v1_art_director import V1Result
from content_gen.agents.v2_asset_selector import V2Result
from content_gen.ports.image import ImageOutput, MatteImageRequest, SegmentImageRequest, SubjectBox
from content_gen.prompts.blocks.core import mapping, records

from .composer import CutoutLayer
from .design import asset_id, cutout_prefix
from .image_jobs import IMAGE_JOB_FAILURES
from .state import VisualRun


@dataclass(frozen=True)
class CutoutResult:
    layer: CutoutLayer | None = None
    mask: ImageOutput | None = None
    warning: str | None = None


async def prepare_cutout(run: VisualRun, direction: V1Result, selection: V2Result) -> CutoutResult:
    await run.stage("subject_cutout")
    plan = mapping(direction.output["cutout"])
    photo_id = str(plan["asset_id"])
    if not any(
        row["id"] == photo_id and row["use"] != "reject"
        for row in records(selection.output["ranked"])
    ):
        return CutoutResult(warning="cutout_dropped:rejected_by_selector")

    # V1 checked the approved photo and its brand against this same scoped snapshot.
    candidates = mapping(run.snapshot["retrieval_candidates"])
    photo = next(row for row in records(candidates["photos"]) if row["asset_id"] == photo_id)
    alt = " ".join(str(photo["description"]).split()[:25]) or "Brand photo"
    cached = photo.get("mask_asset_id")
    if isinstance(cached, str):
        return CutoutResult(
            layer=CutoutLayer(photo_id, cached, alt, "deterministic", None, direction.prompt_ref)
        )

    source = await run.deps.asset_locator.source_key(run.brand_id, photo_id)
    await run.checkpoint()
    if not source or not source.strip():
        return CutoutResult(warning="cutout_unavailable:no_source_key")

    layout = mapping(direction.output["layout_intent"])
    box_data = mapping(layout["subject_box"])
    box = SubjectBox(*(cast(float, box_data[key]) for key in ("x", "y", "w", "h")))
    # Normalize signed zero so equivalent boxes use the same worker idempotency key.
    box_coords = tuple(value or 0.0 for value in (box.x, box.y, box.w, box.h))
    identity = (run.brand_id, photo_id, photo["source_revision_id"], box_coords)
    digest = sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
    prefix = f"{cutout_prefix(run.brand_id)}/{digest}"
    try:
        (coarse,) = await run.image_job(
            SegmentImageRequest(f"{digest}:segment", source, box, f"{prefix}/segment")
        )
        run.ctx.provenance.record_image(
            "image_segment", direction.prompt_ref, coarse.model, coarse.seed
        )
        (mask,) = await run.image_job(
            MatteImageRequest(f"{digest}:matte", source, coarse.s3_key, f"{prefix}/matte")
        )
    except IMAGE_JOB_FAILURES:
        return CutoutResult(warning="cutout_unavailable")

    await run.checkpoint()
    if (mask.width, mask.height) != (coarse.width, coarse.height):
        return CutoutResult(warning="cutout_unavailable")
    run.ctx.provenance.record_image("image_matte", direction.prompt_ref, mask.model, mask.seed)
    return CutoutResult(
        layer=CutoutLayer(
            photo_id, asset_id(mask.s3_key), alt, mask.model, mask.seed, direction.prompt_ref
        ),
        mask=mask,
    )
