"""Background-task stub executor; the real runner can replace the Executor port."""

from collections.abc import Callable, Mapping
from typing import Protocol, cast

from fastapi import BackgroundTasks

from content_gen.api.errors import ErrorCode
from content_gen.contracts import ContractViolation, validate_payload
from content_gen.operations.models import (
    TERMINAL_STATUSES,
    OperationRecord,
    OperationStatus,
    Progress,
    utc_now,
)
from content_gen.operations.store import OperationStore
from content_gen.operations.stubs import StubError, failure_result, result_schema, run_stub


class Executor(Protocol):
    def schedule(self, operation_id: str) -> None: ...


Pipeline = Callable[[OperationRecord], dict[str, object]]
ExecutorFactory = Callable[[OperationStore, BackgroundTasks], Executor]


def finalize_result(record: OperationRecord, result: dict[str, object] | None) -> None:
    """Validate every terminal result, replacing invalid output with a validated failure."""
    try:
        validate_payload(result_schema(record.operation_type), result)
        if result is None or result["brand_id"] != record.brand_id:
            raise StubError(ErrorCode.OUTPUT_INVALID, "Result brand_id does not match request")
        if result["status"] not in TERMINAL_STATUSES:
            raise StubError(ErrorCode.OUTPUT_INVALID, "Executor returned a nonterminal result")
        progress = cast(Mapping[str, int], result["progress"])
        Progress(done=progress["done"], total=progress["total"])
    except (ContractViolation, StubError, ValueError):
        result = failure_result(record, ErrorCode.OUTPUT_INVALID, "Result failed output validation")
        # Validate the replacement too: never let an invalid result cross the boundary.
        validate_payload(result_schema(record.operation_type), result)
    record.result = result
    record.status = cast(OperationStatus, result["status"])
    record.stage = cast(str, result["stage"])
    progress = cast(Mapping[str, int], result["progress"])
    record.progress = Progress(done=progress["done"], total=progress["total"])
    record.error = cast(dict[str, object] | None, result.get("error"))
    record.warnings = cast(list[str], result["warnings"])
    record.needs_input = cast(list[str], result["needs_input"])
    record.completed_at = record.completed_at or utc_now()


class StubExecutor:
    def __init__(
        self, store: OperationStore, tasks: BackgroundTasks, *, pipeline: Pipeline = run_stub
    ) -> None:
        self._store = store
        self._tasks = tasks
        self._pipeline = pipeline

    def schedule(self, operation_id: str) -> None:
        self._tasks.add_task(self.run, operation_id)

    async def run(self, operation_id: str) -> None:
        record = await self._store.get(operation_id)
        if record is None or record.status in TERMINAL_STATUSES:
            return
        if record.cancel_requested:
            result = failure_result(
                record, ErrorCode.CANCELLED, "Operation was cancelled", status="cancelled"
            )
        else:
            record.status = "running"
            record.stage = "stub"
            record.started_at = utc_now()
            await self._store.update(record)
            # Re-read after the state transition so a concurrent cancel is not lost.
            latest = await self._store.get(operation_id)
            if latest is not None and latest.cancel_requested:
                result = failure_result(
                    record, ErrorCode.CANCELLED, "Operation was cancelled", status="cancelled"
                )
            else:
                try:
                    result = self._pipeline(record)
                except StubError as exc:
                    result = failure_result(record, exc.code, str(exc))
        finalize_result(record, result)
        await self._store.update(record)
