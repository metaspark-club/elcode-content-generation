"""Expose the caption graph as the generate_captions operation."""

from collections.abc import Mapping
from typing import cast

from content_gen.agents.c4_checks import BriefPrice, brief_prices
from content_gen.agents.caption_types import CaptionCandidate
from content_gen.operations.models import ErrorCode, OperationRecord, TerminalOutcome, failed
from content_gen.operations.outcome import succeeded
from content_gen.operations.runner import Pipeline, StageContext
from content_gen.operations.snapshot import SnapshotInputError, load_pinned_snapshot
from content_gen.pipelines.captions import CaptionGraphDeps, CaptionRequest, run_caption_graph
from content_gen.pipelines.captions.graph import CaptionGraphOutcome
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.blocks.prices import WithheldPriceItemError

_BUTTON_PINS = ("segment_id", "pillar_id", "campaign_id", "objective_id", "cta_id")
CaptionOperationDeps = CaptionGraphDeps


def _invalid_request(message: str) -> CaptionGraphOutcome:
    return CaptionGraphOutcome(
        "failed", error_code=ErrorCode.INVALID_REQUEST, error_message=message
    )


async def _generate(
    record: OperationRecord, ctx: StageContext, deps: CaptionOperationDeps
) -> CaptionGraphOutcome:
    # The API validated the stored request against the operation schema.
    request = record.request
    try:
        snapshot = load_pinned_snapshot(request)
    except SnapshotInputError as exc:
        return _invalid_request(str(exc))

    data = cast(Mapping[str, object], request["input"])
    brief = cast(Mapping[str, object] | None, data.get("brief"))
    prices: tuple[BriefPrice, ...] = ()
    if brief is None:
        channels = records(mapping(snapshot.get("fields")).get("p.channels"))
        platform = str(channels[0]["platform"]) if channels else ""
        button = None
    else:
        platform = cast(str, brief["platform"])
        button = {key: cast(str | None, brief.get(key)) for key in _BUTTON_PINS}
        prices = brief_prices(brief)

    rows = cast(list[object] | None, data.get("previous_candidates"))
    try:
        previous = tuple(CaptionCandidate.from_dict(row) for row in rows) if rows else None
    except ValueError:
        return _invalid_request("Previous caption candidates are invalid")

    return await run_caption_graph(
        CaptionRequest(
            snapshot=snapshot,
            brand_id=record.brand_id,
            platform=platform,
            button=button,
            request_text=cast(str | None, data.get("user_request")),
            previous=previous,
            revision_instructions=cast(str | None, data.get("revision_instructions")),
            prices=prices,
        ),
        deps,
        ctx,
    )


def make_generate_captions_pipeline(deps: CaptionOperationDeps) -> Pipeline:
    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        try:
            graph = await _generate(record, ctx, deps)
        except WithheldPriceItemError as exc:
            return failed(ErrorCode.INVALID_REQUEST, str(exc))
        if graph.status in ("ready", "clarify") and graph.output is not None:
            return succeeded(
                graph.output,
                warnings=graph.warnings,
                needs_input=graph.needs_input,
                injection_suspected=graph.injection_suspected,
                receipts=graph.receipts,
            )
        code = (
            ErrorCode.UNSUPPORTED_LANGUAGE
            if graph.status == "unsupported_language"
            else ErrorCode(graph.error_code or ErrorCode.INVALID_OUTPUT)
        )
        return failed(
            code,
            graph.error_message or "Caption proposal was unavailable",
            {"needs_input": list(graph.needs_input)} if graph.needs_input else None,
        )

    return pipeline
