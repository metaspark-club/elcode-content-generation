"""Async operation execution and restart recovery for a single service instance.

The in-process queue does not coordinate claims between service instances.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType

from content_gen.api.errors import ErrorCode
from content_gen.operations.models import TERMINAL_STATUSES, OperationRecord, Progress, utc_now
from content_gen.operations.store import OperationStore
from content_gen.operations.stubs import failure_result, finalize_result
from content_gen.ports.model import ModelError

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUTS: Mapping[str, float] = MappingProxyType(
    {
        "generate_captions": 90.0,
        "rewrite_caption_field": 30.0,
        "clarify": 30.0,
        "generate_visual_draft": 300.0,
        "regenerate_background": 300.0,
        "interpret_feedback": 30.0,
    }
)


@dataclass(frozen=True)
class RunnerConfig:
    workers: int = 2
    timeouts: Mapping[str, float] = field(default_factory=lambda: DEFAULT_TIMEOUTS)
    max_attempts: int = 2

    def __post_init__(self) -> None:
        if self.workers < 1 or self.max_attempts < 1:
            raise ValueError("Worker and operation attempt limits must be positive")
        if any(not isfinite(value) or value <= 0 for value in self.timeouts.values()):
            raise ValueError("Timeouts must be finite and positive")


@dataclass
class RecoveryReport:
    requeued: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


# Control signal named by the runner's public interface (#39).
class OperationCancelled(Exception):  # noqa: N818
    """The store has recorded a cancellation request."""


class StageContext:
    def __init__(self, store: OperationStore, record: OperationRecord) -> None:
        self._store = store
        self._record = record

    async def stage(self, name: str, done: int, total: int) -> None:
        """Persist a stage boundary and check cancellation on both sides of the write."""
        await self._check_cancelled()
        progress = Progress(done=done, total=total)
        self._record.stage = name
        self._record.progress = progress
        await self._store.update(self._record)
        await self._check_cancelled()

    async def _check_cancelled(self) -> None:
        current = await self._store.get(self._record.operation_id)
        if current is None:
            raise RuntimeError("Running operation is missing from the store")
        if current.cancel_requested or current.status == "cancelled":
            raise OperationCancelled


Pipeline = Callable[[OperationRecord, StageContext], Awaitable[dict[str, object]]]


class OperationRunner:
    def __init__(
        self, store: OperationStore, pipelines: Mapping[str, Pipeline], config: RunnerConfig
    ) -> None:
        self._store = store
        self._pipelines = pipelines
        self._config = config
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._scheduled: set[str] = set()
        self._workers: list[asyncio.Task[None]] = []

    async def start(self) -> None:
        if not self._workers:
            self._workers = [
                asyncio.create_task(self._worker()) for _ in range(self._config.workers)
            ]

    def schedule(self, operation_id: str) -> None:
        if operation_id not in self._scheduled:
            self._scheduled.add(operation_id)
            self._queue.put_nowait(operation_id)

    async def drain(self) -> None:
        await self._queue.join()

    async def stop(self) -> None:
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    async def recover(self) -> RecoveryReport:
        """Reschedule persisted work left by a previous process at startup."""
        report = RecoveryReport()
        for record in await self._store.list_unfinished():
            if record.status == "running":
                if record.attempts >= self._config.max_attempts:
                    await self._fail_interrupted(record)
                    report.failed.append(record.operation_id)
                    continue
                record.status = "queued"
                record.stage = "requeued"
                await self._store.update(record)
            self.schedule(record.operation_id)
            report.requeued.append(record.operation_id)
        return report

    async def _fail_interrupted(self, record: OperationRecord) -> None:
        result = failure_result(record, ErrorCode.MODEL_UNAVAILABLE, "interrupted repeatedly")
        finalize_result(record, result)
        await self._store.update(record)

    async def _worker(self) -> None:
        while True:
            operation_id = await self._queue.get()
            try:
                await self._run(operation_id)
            except Exception:
                logger.exception("Could not process operation %s", operation_id)
            finally:
                self._scheduled.discard(operation_id)
                self._queue.task_done()

    async def _run(self, operation_id: str) -> None:
        record = await self._store.get(operation_id)
        if record is None or record.status in TERMINAL_STATUSES:
            return
        if record.attempts >= self._config.max_attempts:
            await self._fail_interrupted(record)
            return
        record.status = "running"
        record.started_at = utc_now()
        record.attempts += 1
        await self._store.update(record)
        record = await self._store.get(operation_id)
        if record is None or record.status in TERMINAL_STATUSES:
            return

        try:
            if record.cancel_requested:
                raise OperationCancelled
            pipeline = self._pipelines[record.operation_type]
            timeout = self._config.timeouts[record.operation_type]
            result = await asyncio.wait_for(
                pipeline(record, StageContext(self._store, record)), timeout
            )
            finalize_result(record, result)
        except OperationCancelled:
            finalize_result(
                record,
                failure_result(
                    record, ErrorCode.CANCELLED, "Operation was cancelled", status="cancelled"
                ),
            )
        except TimeoutError:
            finalize_result(
                record, failure_result(record, ErrorCode.TIMEOUT, "Operation exceeded its timeout")
            )
        except ModelError:
            finalize_result(
                record, failure_result(record, ErrorCode.MODEL_UNAVAILABLE, "Model unavailable")
            )
        except Exception:
            logger.exception("Internal pipeline error for operation %s", operation_id)
            finalize_result(
                record,
                failure_result(record, ErrorCode.MODEL_UNAVAILABLE, "internal pipeline error"),
            )
        await self._store.update(record)
