"""Visual operation factories: load pinned context and validate terminal envelopes."""

from collections.abc import Awaitable, Callable, Mapping
from hashlib import sha256
from typing import Literal, cast

from jsonschema import ValidationError

from content_gen import __version__
from content_gen.agents.v0_poster_copy import V0Error
from content_gen.agents.v1_art_director import V1Error
from content_gen.agents.v2_asset_selector import V2Error
from content_gen.agents.v3_vision_critic import V3Error
from content_gen.agents.v4_alt_text import V4Error
from content_gen.api.errors import RETRYABLE, ErrorCode
from content_gen.contracts import ContractViolation, validate_payload
from content_gen.pipelines.visuals.composer import ComposeError
from content_gen.pipelines.visuals.graph import DRAFT_STAGES, run_visual_draft
from content_gen.pipelines.visuals.regenerate import REGENERATE_STAGES, run_regenerate
from content_gen.pipelines.visuals.state import (
    BackgroundMode,
    RegenerateRequest,
    VisualDraftRequest,
    VisualGraphDeps,
    VisualInputError,
    VisualOutputError,
    VisualResult,
    VisualRun,
)
from content_gen.ports.context import ContextPort, SnapshotNotFoundError
from content_gen.ports.model import ModelError
from content_gen.prompts.blocks.core import mapping, records, strings
from content_gen.prompts.structured import StructuredOutputError

from .models import OperationRecord
from .runner import Pipeline, StageContext
from .stubs import result_envelope, result_schema


async def _snapshot(record: OperationRecord, context: ContextPort) -> Mapping[str, object]:
    snapshot_id = cast(str | None, record.request.get("snapshot_id"))
    snapshot = cast(Mapping[str, object] | None, record.request.get("context"))
    if snapshot is None:
        if snapshot_id is None:
            raise VisualInputError("Provide a snapshot reference or inline context")
        try:
            loaded = await context.load(record.brand_id, snapshot_id)
        except SnapshotNotFoundError as exc:
            raise VisualInputError("Snapshot not found for the requested brand") from exc
        snapshot = loaded.model_dump(mode="json", by_alias=True, exclude_unset=True)
    if snapshot.get("brand_id") != record.brand_id:
        raise VisualInputError("Snapshot brand does not match the request")
    if snapshot_id is not None and snapshot.get("snapshot_id", snapshot_id) != snapshot_id:
        raise VisualInputError("Snapshot ID does not match the request")
    return snapshot


async def _draft(data: Mapping[str, object], run: VisualRun) -> VisualResult:
    # The API already validated the stored request against the operation contract.
    caption = mapping(data["approved_caption"])
    return await run_visual_draft(
        VisualDraftRequest(
            post_id=str(caption["post_id"]),
            caption=str(caption["caption"]),
            fact_ids=tuple(str(row["fact_id"]) for row in records(caption["claims_used"])),
            brief=mapping(data["brief"]),
            campaign_id=cast(str | None, data["campaign_id"]),
            template_preference=cast(str | None, data["template_preference"]),
            background_mode=cast(BackgroundMode, data["background_mode"]),
            selected_asset_ids=tuple(strings(data["selected_asset_ids"])),
            language=str(data["language"]),
        ),
        run,
    )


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
    async def pipeline(record: OperationRecord, ctx: StageContext) -> dict[str, object]:
        recorder = ctx.provenance
        schema = result_schema(record.operation_type)

        def envelope(status: Literal["succeeded", "failed"]) -> dict[str, object]:
            return result_envelope(
                record,
                status,
                {
                    "pipeline_version": __version__,
                    "bundle_version": 1,
                    "content_hash": sha256(b"").hexdigest(),
                    **recorder.snapshot_provenance(),
                    **recorder.result_provenance(),
                },
            )

        try:
            snapshot = await _snapshot(record, deps.context)
            recorder.pin_snapshot(snapshot.get("package_version"), snapshot.get("content_hash"))
            run = VisualRun(record.operation_id, record.brand_id, snapshot, deps, ctx, stages)
            visual = await invoke(mapping(record.request["input"]), run)
            result = envelope("succeeded")
            result.update(
                output=visual.output,
                warnings=list(dict.fromkeys(visual.warnings)),
                needs_input=list(dict.fromkeys(visual.needs_input)),
            )
            if visual.injection_suspected:
                result["injection_suspected"] = True
            validate_payload(schema, result)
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
            message = "Visual output is invalid" if code == ErrorCode.OUTPUT_INVALID else str(exc)
        except (StructuredOutputError, ContractViolation, ValidationError):
            code, message = ErrorCode.OUTPUT_INVALID, "Visual output is invalid"
        except ModelError:
            code, message = ErrorCode.MODEL_UNAVAILABLE, "Model unavailable"
        except ComposeError as exc:
            code, message = ErrorCode.INVALID_INPUT, str(exc)
        else:
            return result

        result = envelope("failed")
        result["error"] = {"code": code.value, "message": message, "retryable": RETRYABLE[code]}
        validate_payload(schema, result)
        return result

    return pipeline


def make_generate_visual_draft_pipeline(deps: VisualGraphDeps) -> Pipeline:
    return _make_pipeline(deps, DRAFT_STAGES, _draft)


def make_regenerate_background_pipeline(deps: VisualGraphDeps) -> Pipeline:
    return _make_pipeline(deps, REGENERATE_STAGES, _regenerate)
