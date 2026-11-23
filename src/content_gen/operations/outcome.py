"""Finalize pipeline outcomes before making terminal state visible."""

import logging
from collections.abc import Iterable

from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import validate_shared
from content_gen.operations.models import (
    TERMINAL_STATUSES,
    ErrorCode,
    OperationRecord,
    Progress,
    TerminalOutcome,
    failed,
    utc_now,
)
from content_gen.operations.serialization import result_body
from content_gen.prompts.blocks.core import strings

logger = logging.getLogger(__name__)


def succeeded(
    output: dict[str, object],
    *,
    warnings: Iterable[str] = (),
    needs_input: Iterable[str] = (),
    injection_suspected: bool = False,
) -> TerminalOutcome:
    return TerminalOutcome(
        "succeeded",
        output={
            **output,
            "warnings": list(dict.fromkeys((*strings(output.get("warnings")), *warnings))),
            "needs_input": list(dict.fromkeys((*strings(output.get("needs_input")), *needs_input))),
            "injection_suspected": output.get("injection_suspected") is True or injection_suspected,
        },
    )


def finalize(record: OperationRecord, outcome: TerminalOutcome) -> None:
    try:
        if outcome.state not in TERMINAL_STATUSES:
            raise ContractViolation("operation-status", [("$.state", "Expected a terminal state")])
        if outcome.state == "succeeded":
            result_body(record, outcome)
        elif outcome.state == "failed":
            validate_shared("error", outcome.error)
    except ContractViolation as exc:
        logger.warning("Operation %s failed %s validation", record.operation_id, exc.schema)
        outcome = TerminalOutcome(
            "failed",
            error=failed(ErrorCode.INVALID_OUTPUT, "Result failed output validation").error,
            provenance=outcome.provenance,
        )
    record.outcome = outcome
    record.status = outcome.state
    if outcome.state == "succeeded" and record.progress.total:
        record.progress = Progress(record.progress.total, record.progress.total)
    record.completed_at = record.completed_at or utc_now()
