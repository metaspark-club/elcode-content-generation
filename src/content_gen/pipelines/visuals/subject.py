"""Prepare the approved foreground mask before generating a background (#95)."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass

from content_gen.agents.v1_art_director import V1Result
from content_gen.agents.v2_asset_selector import V2Result
from content_gen.agents.v2_checks import cutout_photo, cutout_photo_rejection
from content_gen.contracts import ContractViolation
from content_gen.operations.snapshot import image_asset_conflicts
from content_gen.ports.image import ImageOutput, MatteImageRequest, SegmentImageRequest, SubjectBox
from content_gen.ports.object_store import is_object_key
from content_gen.prompts.blocks.core import mapping, records

from .composer import CutoutLayer
from .design import asset_id, cutout_cache_id, cutout_prefix
from .image_jobs import IMAGE_JOB_FAILURES, ImageJobFailed
from .state import VisualRun

logger = logging.getLogger(__name__)


def draft_photo_sources(
    sources: object, snapshot: Mapping[str, object], *, log_drops: bool = False
) -> dict[str, str]:
    keys: dict[str, str] = {}
    dropped = 0
    for index, row in enumerate(records(sources)):
        photo_id = str(row["asset_id"])
        if cutout_photo(snapshot, photo_id) is None:
            dropped += 1
            continue
        key = str(row["s3_key"])
        path = f"$.input.photo_sources[{index}]"
        if not is_object_key(key):
            raise ContractViolation(
                "content-generate-visual-draft-input",
                [(f"{path}.s3_key", "Invalid object key")],
            )
        if photo_id in keys:
            raise ContractViolation(
                "content-generate-visual-draft-input",
                [(f"{path}.asset_id", "Supply one source key per photo")],
            )
        keys[photo_id] = key
    if dropped and log_drops:
        logger.warning("Ignored out-of-scope photo sources", extra={"dropped_count": dropped})
    return keys


async def has_available_cutout(run: VisualRun) -> bool:
    candidates = mapping(run.snapshot["retrieval_candidates"])
    for photo in records(candidates["photos"]):
        if cutout_photo_rejection(photo) is not None:
            continue
        mask = photo.get("mask_asset_id")
        if isinstance(mask, str):
            if not image_asset_conflicts(run.snapshot, mask):
                return True
            continue
        if run.deps.cutout_enabled:
            source = await run.deps.asset_locator.source_key(run.brand_id, str(photo["asset_id"]))
            await run.checkpoint()
            if source is not None and is_object_key(source):
                return True
    return False


async def generate_cutout_mask(
    run: VisualRun,
    photo_id: str,
    source_revision_id: str,
    source: str,
    *,
    prompt_ref: str | None = None,
) -> ImageOutput:
    # Layout coordinates describe the canvas; segment the main subject in the source frame.
    box = SubjectBox(0, 0, 1, 1)
    digest = cutout_cache_id(run.brand_id, photo_id, source_revision_id)
    prefix = f"{cutout_prefix(run.brand_id)}/{digest}"
    (coarse,) = await run.image_job(
        SegmentImageRequest(f"{digest}:segment", source, box, f"{prefix}/segment")
    )
    run.ctx.provenance.record_image("image_segment", prompt_ref, coarse.model, coarse.seed)
    (mask,) = await run.image_job(
        MatteImageRequest(f"{digest}:matte", source, coarse.s3_key, f"{prefix}/matte")
    )
    await run.checkpoint()
    if (mask.width, mask.height) != (coarse.width, coarse.height):
        raise ImageJobFailed(f"{digest}:matte", "Matte dimensions must match segmentation")
    run.ctx.provenance.record_image("image_matte", prompt_ref, mask.model, mask.seed)
    return mask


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
    if source is None or not is_object_key(source):
        return CutoutResult(warning="cutout_unavailable:no_source_key")
    if not run.deps.cutout_enabled:
        return CutoutResult(warning="cutout_unavailable")
    try:
        mask = await generate_cutout_mask(
            run, photo_id, str(photo["source_revision_id"]), source, prompt_ref=direction.prompt_ref
        )
    except IMAGE_JOB_FAILURES:
        return CutoutResult(warning="cutout_unavailable")

    return CutoutResult(
        layer=CutoutLayer(
            photo_id, asset_id(mask.s3_key), alt, mask.model, mask.seed, direction.prompt_ref
        ),
        mask=mask,
    )
