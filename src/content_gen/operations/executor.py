"""Background-task stub executor; the real runner can replace the Executor port."""

import logging
from collections.abc import Callable
from typing import Protocol

from fastapi import BackgroundTasks
from fastapi.concurrency import run_in_threadpool

from content_gen.operations.models import (
    TERMINAL_STATUSES,
    ErrorCode,
    OperationRecord,
    Progress,
    TerminalOutcome,
    failed,
    utc_now,
)
from content_gen.operations.outcome import finalize
from content_gen.operations.store import OperationStore
from content_gen.operations.stubs import run_stub, with_stub_provenance

logger = logging.getLogger(__name__)


class Executor(Protocol):
    def schedule(self, operation_id: str) -> None: ...


Pipeline = Callable[[OperationRecord], TerminalOutcome]
ExecutorFactory = Callable[[OperationStore, BackgroundTasks], Executor]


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
        record.status = "running"
        record.stage = "stub"
        record.started_at = utc_now()
        await self._store.update(record)
        # A queued cancellation may have finalized the operation during startup.
        record = await self._store.get(operation_id)
        if record is None or record.status in TERMINAL_STATUSES:
            return
        if record.cancel_requested:
            outcome = TerminalOutcome("cancelled")
        else:
            try:
                outcome = await run_in_threadpool(self._pipeline, record)
            except Exception:
                logger.error("Internal pipeline error for operation %s", operation_id)
                outcome = failed(ErrorCode.INTERNAL, "internal pipeline error")
        record.progress = Progress(1, 1)
        finalize(record, with_stub_provenance(record, outcome))
        # The store atomically gives an accepted running cancellation precedence.
        await self._store.update(record)
