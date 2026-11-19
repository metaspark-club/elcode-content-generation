"""Expose the caption graph as the generate_captions operation."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import cast

from content_gen import __version__
from content_gen.adapters.fakes.context import SnapshotNotFoundError
from content_gen.agents.caption_types import CaptionCandidate
from content_gen.api.errors import RETRYABLE, ErrorCode
from content_gen.contracts import validate_payload
from content_gen.operations.models import OperationRecord
from content_gen.operations.runner import Pipeline, StageContext
from content_gen.operations.stubs import result_envelope, result_schema
from content_gen.pipelines.captions import (
    CaptionGraphDeps,
    CaptionGraphResult,
    CaptionRequest,
    run_caption_graph,
)
from content_gen.ports.context import ContextPort
from content_gen.prompts.blocks.core import mapping, records

_BUTTON_PINS = ("segment_id", "pillar_id", "campaign_id", "objective_id", "cta_id")
_RESULT_SCHEMA = result_schema("generate_captions")


@dataclass(frozen=True)
class CaptionOperationDeps(CaptionGraphDeps):
    context: ContextPort


def _invalid_input(message: str) -> CaptionGraphResult:
    return CaptionGraphResult("failed", error_code=ErrorCode.INVALID_INPUT, error_message=message)


async def _generate(
    record: OperationRecord, ctx: StageContext, deps: CaptionOperationDeps
) -> CaptionGraphResult:
    # The API validated the stored request against the operation schema.
    request = record.request
    snapshot_id = cast(str | None, request.get("snapshot_id"))
    snapshot = cast(Mapping[str, object] | None, request.get("context"))
    if snapshot is None:
        if snapshot_id is None:
            return _invalid_input("Provide a snapshot reference or inline context")
        try:
            loaded = await deps.context.load(record.brand_id, snapshot_id)
        except SnapshotNotFoundError:
            return _invalid_input("Snapshot not found for the requested brand")
        snapshot = loaded.model_dump(mode="json", by_alias=True, exclude_unset=True)
    if snapshot.get("brand_id") != record.brand_id:
        return _invalid_input("Snapshot brand does not match the request")
    if snapshot_id is not None and snapshot.get("snapshot_id", snapshot_id) != snapshot_id:
        return _invalid_input("Snapshot ID does not match the request")
    ctx.provenance.pin_snapshot(snapshot.get("package_version"), snapshot.get("content_hash"))

    data = cast(Mapping[str, object], request["input"])
    brief = cast(Mapping[str, str | None] | None, data.get("brief"))
    if brief is None:
        channels = records(mapping(snapshot.get("fields")).get("p.channels"))
        platform = str(channels[0]["platform"]) if channels else ""
        button = None
    else:
        platform = cast(str, brief["platform"])
        button = {key: brief.get(key) for key in _BUTTON_PINS}

    rows = cast(list[object] | None, data.get("previous_candidates"))
    try:
        previous = tuple(CaptionCandidate.from_dict(row) for row in rows) if rows else None
    except ValueError:
        return _invalid_input("Previous caption candidates are invalid")

    return await run_caption_graph(
        CaptionRequest(
            snapshot=snapshot,
            brand_id=record.brand_id,
            platform=platform,
            button=button,
            request_text=cast(str | None, data.get("user_request")),
            previous=previous,
            revision_instructions=cast(str | None, data.get("revision_instructions")),
        ),
        deps,
        ctx,
    )


def make_generate_captions_pipeline(deps: CaptionOperationDeps) -> Pipeline:
    async def pipeline(record: OperationRecord, ctx: StageContext) -> dict[str, object]:
        graph = await _generate(record, ctx, deps)
        succeeded = graph.status in ("ready", "clarify")
        result = result_envelope(
            record,
            "succeeded" if succeeded else "failed",
            {
                "pipeline_version": __version__,
                # Required placeholders when no snapshot could be resolved.
                "bundle_version": 1,
                "content_hash": sha256(b"").hexdigest(),
                **ctx.provenance.snapshot_provenance(),
                **ctx.provenance.result_provenance(),
            },
        )
        result.update(warnings=list(graph.warnings), needs_input=list(graph.needs_input))
        if graph.injection_suspected:
            result["injection_suspected"] = True
        if succeeded:
            result["output"] = graph.output
            result["progress"] = {"done": record.progress.done, "total": record.progress.done}
        else:
            if graph.status == "unsupported_language":
                code = ErrorCode.UNSUPPORTED_LANGUAGE
            elif graph.error_code is not None:
                code = ErrorCode(graph.error_code)
            else:
                raise ValueError("Failed caption graph result is missing its error code")
            result["error"] = {
                "code": code.value,
                "message": graph.error_message,
                "retryable": RETRYABLE[code],
            }
        validate_payload(_RESULT_SCHEMA, result)
        return result

    return pipeline
