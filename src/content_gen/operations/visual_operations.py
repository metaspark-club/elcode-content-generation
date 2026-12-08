"""Visual operation factories: load pinned context and validate terminal envelopes."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace

from jsonschema import ValidationError

from content_gen.agents.v0_poster_copy import V0Error
from content_gen.agents.v1_art_director import V1Error
from content_gen.agents.v2_asset_selector import V2Error
from content_gen.agents.v3_vision_critic import V3Error
from content_gen.agents.v4_alt_text import V4Error
from content_gen.contracts import ContractViolation
from content_gen.pipelines.visuals.composer import ComposeError
from content_gen.pipelines.visuals.graph import DRAFT_STAGES, run_visual_draft
from content_gen.pipelines.visuals.image_jobs import (
    IMAGE_JOB_FAILURES,
    ImageJobTimeout,
    asset_receipt,
)
from content_gen.pipelines.visuals.regenerate import REGENERATE_STAGES, run_regenerate
from content_gen.pipelines.visuals.state import (
    RegenerateRequest,
    VisualDraftRequest,
    VisualGraphDeps,
    VisualInputError,
    VisualOutputError,
    VisualResult,
    VisualRun,
)
from content_gen.pipelines.visuals.subject import draft_photo_sources, generate_cutout_mask
from content_gen.ports.asset_locator import PhotoSourceLocator
from content_gen.ports.model import ModelError
from content_gen.prompts.blocks.core import mapping
from content_gen.prompts.structured import StructuredOutputError

from .models import ErrorCode, OperationRecord, TerminalOutcome, failed
from .outcome import succeeded
from .runner import Pipeline, StageContext
from .snapshot import SnapshotInputError, load_pinned_snapshot


async def _draft(data: Mapping[str, object], run: VisualRun) -> VisualResult:
    if "photo_sources" in data:
        keys = draft_photo_sources(data["photo_sources"], run.snapshot)
        locator = PhotoSourceLocator(run.brand_id, keys)
        run = replace(run, deps=replace(run.deps, asset_locator=locator))
    return await run_visual_draft(VisualDraftRequest.from_input(data), run)


async def _regenerate(data: Mapping[str, object], run: VisualRun) -> VisualResult:
    return await run_regenerate(
        RegenerateRequest(
            mapping(data["design_document"]), str(data["constraint_text"]), str(data["language"])
        ),
        run,
    )


def _make_pipeline(
    deps: VisualGraphDeps,
    stages: tuple[str, ...],
    invoke: Callable[[Mapping[str, object], VisualRun], Awaitable[VisualResult]],
) -> Pipeline:
    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        try:
            snapshot = load_pinned_snapshot(record.request)
            run = VisualRun(record.operation_id, record.brand_id, snapshot, deps, ctx, stages)
            visual = await invoke(mapping(record.request["input"]), run)
            return succeeded(
                visual.output,
                warnings=visual.warnings,
                needs_input=visual.needs_input,
                injection_suspected=visual.injection_suspected,
            )
        except (
            V0Error,
            V1Error,
            V2Error,
            V3Error,
            V4Error,
            VisualInputError,
            VisualOutputError,
        ) as exc:
            code = ErrorCode(exc.code)
            message = "Visual output is invalid" if code == ErrorCode.INVALID_OUTPUT else str(exc)
        except (StructuredOutputError, ContractViolation, ValidationError):
            code, message = ErrorCode.INVALID_OUTPUT, "Visual output is invalid"
        except ModelError:
            code, message = ErrorCode.UNAVAILABLE, "Model unavailable"
        except (ComposeError, SnapshotInputError) as exc:
            code, message = ErrorCode.INVALID_REQUEST, str(exc)
        return failed(
            code, message, {"needs_input": [message]} if code == ErrorCode.NEEDS_INPUT else None
        )

    return pipeline


def make_generate_visual_draft_pipeline(deps: VisualGraphDeps) -> Pipeline:
    return _make_pipeline(deps, DRAFT_STAGES, _draft)


def make_regenerate_background_pipeline(deps: VisualGraphDeps) -> Pipeline:
    return _make_pipeline(deps, REGENERATE_STAGES, _regenerate)


def make_remove_background_pipeline(deps: VisualGraphDeps) -> Pipeline:
    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        if not deps.cutout_enabled:
            return failed(
                ErrorCode.UNAVAILABLE, "Cut-out backend is not configured", retryable=False
            )
        data = mapping(record.request["input"])
        run = VisualRun(record.operation_id, record.brand_id, {}, deps, ctx, ("subject_cutout",))
        await run.stage("subject_cutout")
        try:
            mask = await generate_cutout_mask(
                run, str(data["asset_id"]), str(data["source_revision_id"]), str(data["s3_key"])
            )
        except ImageJobTimeout:
            return failed(ErrorCode.TIMEOUT, "Cut-out image job timed out")
        except IMAGE_JOB_FAILURES:
            return failed(ErrorCode.UNAVAILABLE, "Cut-out image processing failed")
        return TerminalOutcome(
            "succeeded", output={"mask_asset": asset_receipt(mask), "warnings": []}
        )

    return pipeline
