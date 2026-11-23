"""Run R1 as a single cancellable stage and return a contract-validated proposal."""

from collections.abc import Mapping
from typing import Literal, cast

from content_gen.agents.r1_feedback import FeedbackInput, R1Error, interpret_feedback
from content_gen.pipelines.clarify import ModelDeps
from content_gen.ports.model import ModelError
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.untrusted import detect_instructions

from .models import ErrorCode, OperationRecord, TerminalOutcome, failed
from .outcome import succeeded
from .runner import Pipeline, StageContext
from .snapshot import SnapshotInputError, load_pinned_snapshot

_STAGE = "feedback_interpreter"


FeedbackDeps = ModelDeps


def _input(data: Mapping[str, object]) -> FeedbackInput:
    # The API validated the stored request; keep the layer and diff rows as given.
    return FeedbackInput(
        comment=str(data["comment"]),
        gate=cast(Literal["caption", "canvas"], data["gate"]),
        remember_ticked=cast(bool, data["remember_ticked"]),
        design_summary=tuple(records(data["design_summary"])),
        recent_diff=tuple(records(data["recent_diff"])),
        caption=str(data["caption"]),
        language=str(data["language"]),
    )


def _warnings(inp: FeedbackInput) -> tuple[str, ...]:
    fields = [("comment", inp.comment), ("caption", inp.caption)]
    for row in inp.design_summary:
        text = mapping(row["props"]).get("text")
        if isinstance(text, str):
            fields.append((f"design_summary.{row['layer_id']}", text))
    fields.extend(
        (f"recent_diff[{i}]", str(row["summary"])) for i, row in enumerate(inp.recent_diff)
    )
    return tuple(
        finding.warning() for ref, text in fields if (finding := detect_instructions(ref, text))
    )


def make_interpret_feedback_pipeline(deps: FeedbackDeps) -> Pipeline:
    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        await ctx.stage(_STAGE, 1, 1)
        try:
            snapshot = load_pinned_snapshot(record.request)
            inp = _input(mapping(record.request["input"]))
            findings = _warnings(inp)
            proposal = await deps.call(
                ctx,
                _STAGE,
                lambda model: interpret_feedback(
                    inp, snapshot, model=model, prompts=deps.prompts, models=deps.models
                ),
            )
            return succeeded(
                {"routing": proposal.routing, "property_patch": proposal.property_patch},
                warnings=(*proposal.warnings, *findings),
                injection_suspected=bool(findings),
            )
        except R1Error as exc:
            code, message = ErrorCode(exc.code), exc.message
        except SnapshotInputError as exc:
            code, message = ErrorCode.INVALID_REQUEST, str(exc)
        except ModelError:
            code, message = ErrorCode.UNAVAILABLE, "Model unavailable"
        return failed(code, message)

    return pipeline
