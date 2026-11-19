"""Background-task stub executor; the real runner can replace the Executor port."""

import logging
from collections.abc import Callable
from typing import Protocol

from fastapi import BackgroundTasks
from fastapi.concurrency import run_in_threadpool

from content_gen.api.errors import ErrorCode
from content_gen.operations.models import TERMINAL_STATUSES, OperationRecord, utc_now
from content_gen.operations.store import OperationStore
from content_gen.operations.stubs import StubError, failure_result, finalize_result, run_stub

logger = logging.getLogger(__name__)


class Executor(Protocol):
    def schedule(self, operation_id: str) -> None: ...


Pipeline = Callable[[OperationRecord], dict[str, object]]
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
            result = failure_result(
                record, ErrorCode.CANCELLED, "Operation was cancelled", status="cancelled"
            )
        else:
            try:
                result = await run_in_threadpool(self._pipeline, record)
            except StubError as exc:
                result = failure_result(record, exc.code, str(exc))
            except Exception:
                logger.exception("Internal pipeline error for operation %s", operation_id)
                result = failure_result(
                    record, ErrorCode.MODEL_UNAVAILABLE, "internal pipeline error"
                )
        finalize_result(record, result)
        # The store atomically gives an accepted running cancellation precedence.
        await self._store.update(record)
