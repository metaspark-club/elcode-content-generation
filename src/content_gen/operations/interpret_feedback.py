"""Run R1 as a single cancellable stage and return a contract-validated proposal."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, cast

from content_gen import __version__
from content_gen.agents.r1_feedback import FeedbackInput, R1Error, interpret_feedback
from content_gen.api.errors import RETRYABLE, ErrorCode
from content_gen.contracts import ContractViolation, validate_payload
from content_gen.pipelines.clarify import ModelDeps
from content_gen.ports.context import ContextPort
from content_gen.ports.model import ModelError
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.untrusted import detect_instructions

from .models import OperationRecord
from .runner import Pipeline, StageContext
from .snapshot import SnapshotInputError, load_pinned_snapshot
from .stubs import result_envelope, result_schema

_STAGE = "feedback_interpreter"


@dataclass(frozen=True)
class FeedbackDeps(ModelDeps):
    context: ContextPort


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
    async def pipeline(record: OperationRecord, ctx: StageContext) -> dict[str, object]:
        await ctx.stage(_STAGE, 1, 1)
        recorder = ctx.provenance
        schema = result_schema(record.operation_type)
        findings: tuple[str, ...] = ()

        def envelope(status: Literal["succeeded", "failed"]) -> dict[str, object]:
            result = result_envelope(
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
            # Even an unsupported-language error is returned in English (result contract).
            result["language"] = "en"
            if findings:
                result.update(injection_suspected=True, warnings=list(dict.fromkeys(findings)))
            return result

        try:
            snapshot = await load_pinned_snapshot(record, deps.context)
            recorder.pin_snapshot(snapshot.get("package_version"), snapshot.get("content_hash"))
            inp = _input(mapping(record.request["input"]))
            findings = _warnings(inp)
            await ctx.stage(_STAGE, 1, 1)  # checkpoint after snapshot load
            proposal = await deps.call(
                ctx,
                _STAGE,
                lambda model: interpret_feedback(
                    inp, snapshot, model=model, prompts=deps.prompts, models=deps.models
                ),
            )
            result = envelope("succeeded")
            result.update(
                output={"routing": proposal.routing, "property_patch": proposal.property_patch},
                warnings=list(dict.fromkeys((*proposal.warnings, *findings))),
                needs_input=[],
            )
            validate_payload(schema, result)
        except R1Error as exc:
            code, message = ErrorCode(exc.code), exc.message
        except SnapshotInputError as exc:
            code, message = ErrorCode.INVALID_INPUT, str(exc)
        except ModelError:
            code, message = ErrorCode.MODEL_UNAVAILABLE, "Model unavailable"
        except ContractViolation:
            code, message = ErrorCode.OUTPUT_INVALID, "Feedback output is invalid"
        else:
            return result

        result = envelope("failed")
        result["error"] = {"code": code.value, "message": message, "retryable": RETRYABLE[code]}
        validate_payload(schema, result)
        return result

    return pipeline
