"""Run C9 as one cancellable stage and return only contract-validated output."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from pydantic import ValidationError

from content_gen.agents.c9_clarifier import ClarifyInput, clarify
from content_gen.contracts.boundary import ContractViolation
from content_gen.operations.models import ErrorCode, OperationRecord, TerminalOutcome, failed
from content_gen.operations.outcome import succeeded
from content_gen.operations.provenance import RecordingModelPort
from content_gen.operations.requests import parse_content_request
from content_gen.operations.retry import RetryingModelPort
from content_gen.operations.runner import Pipeline, StageContext
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import StructuredOutputError, StructuredResult
from content_gen.prompts.untrusted import detect_instructions


class _Validated(Protocol):
    @property
    def attempts(self) -> int: ...


@dataclass(frozen=True)
class ModelDeps:
    model: ModelPort
    prompts: PromptRegistry
    models: ModelRegistry

    async def call[T: _Validated](
        self, ctx: StageContext, node: str, invoke: Callable[[ModelPort], Awaitable[T]]
    ) -> T:
        recorder = ctx.provenance
        model = RetryingModelPort(
            RecordingModelPort(self.model, recorder, node=node, checkpoint=ctx.checkpoint)
        )
        async with recorder.logical_call():
            try:
                result = await invoke(model)
            except StructuredOutputError as exc:
                recorder.record_validation(node, exc)
                raise
            # Domain results omit the raw responses; record their validation attempt count.
            recorder.record_validation(node, StructuredResult({}, result.attempts, (), ()))
            return result


@dataclass(frozen=True)
class OperationOutput:
    status: Literal["ready", "unsupported_language", "failed"]
    output: dict[str, object] | None = None
    error_code: str | None = None
    error_message: str | None = None
    injection_suspected: bool = False
    warnings: tuple[str, ...] = ()

    def to_outcome(self) -> TerminalOutcome:
        if self.output is None:
            return failed(
                ErrorCode(self.error_code or ErrorCode.INVALID_OUTPUT),
                self.error_message or "Operation output is invalid",
            )
        return succeeded(
            self.output, warnings=self.warnings, injection_suspected=self.injection_suspected
        )


def unsupported_language() -> OperationOutput:
    return OperationOutput(
        "unsupported_language",
        error_code="unsupported_language",
        error_message="Only English is supported",
    )


def failure(code: str, message: str) -> OperationOutput:
    return OperationOutput("failed", error_code=code, error_message=message)


ClarifyDeps = ModelDeps
ClarifyResult = OperationOutput


async def run_clarify(
    request: Mapping[str, object], deps: ClarifyDeps, ctx: StageContext
) -> ClarifyResult:
    await ctx.stage("clarify", 1, 1)
    raw = mapping(request.get("input"))
    if "language" in raw and raw["language"] != "en":
        return unsupported_language()
    try:
        parse_content_request(request)
        inp = ClarifyInput.model_validate(raw)
    except (ContractViolation, ValidationError):
        return failure("invalid_request", "Invalid clarification request")
    findings = tuple(
        finding.warning()
        for ref, text in (
            ("ambiguity", inp.ambiguity),
            ("request", inp.context.request),
            ("comment", inp.context.comment),
            ("design_summary", inp.context.design_summary),
        )
        if text is not None and (finding := detect_instructions(ref, text))
    )
    try:
        result = await deps.call(
            ctx,
            "clarify",
            lambda model: clarify(inp, model=model, prompts=deps.prompts, models=deps.models),
        )
    except StructuredOutputError as exc:
        outcome = failure("invalid_output", str(exc))
    else:
        outcome = ClarifyResult("ready", result.value)
    return replace(outcome, injection_suspected=bool(findings), warnings=findings)


def make_clarify_pipeline(deps: ClarifyDeps) -> Pipeline:
    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        return (await run_clarify(record.request, deps, ctx)).to_outcome()

    return pipeline
