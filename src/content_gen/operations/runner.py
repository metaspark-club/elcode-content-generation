"""Async operation execution and restart recovery for a single service instance.

The in-process queue does not coordinate claims between service instances.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from math import isfinite
from types import MappingProxyType

from content_gen.contracts import ContractViolation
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
from content_gen.operations.provenance import (
    InMemoryProvenanceSink,
    InvalidModelSeedError,
    ProvenanceRecorder,
    ProvenanceSink,
)
from content_gen.operations.serialization import STAGE_NAME
from content_gen.operations.store import OperationStore
from content_gen.ports.model import ModelError
from content_gen.prompts.structured import StructuredOutputError

logger = logging.getLogger(__name__)

_STORE_RETRY_MAX_DELAY_S = 2.0

DEFAULT_TIMEOUTS: Mapping[str, float] = MappingProxyType(
    {
        "content.generate_captions": 90.0,
        "content.rewrite_caption_field": 30.0,
        "content.clarify": 30.0,
        "content.generate_visual_draft": 300.0,
        "content.regenerate_background": 300.0,
        "content.interpret_feedback": 30.0,
    }
)


@dataclass(frozen=True)
class RunnerConfig:
    workers: int = 2
    timeouts: Mapping[str, float] = field(default_factory=lambda: DEFAULT_TIMEOUTS)
    max_attempts: int = 2
    terminal_write_base_delay_s: float = 0.05
    shutdown_grace_s: float = 10.0

    def __post_init__(self) -> None:
        if self.workers < 1 or self.max_attempts < 1:
            raise ValueError("Worker and operation attempt limits must be positive")
        if any(not isfinite(value) or value <= 0 for value in self.timeouts.values()):
            raise ValueError("Timeouts must be finite and positive")
        if not isfinite(self.terminal_write_base_delay_s) or self.terminal_write_base_delay_s < 0:
            raise ValueError("Terminal write retry delay must be finite and nonnegative")
        if not isfinite(self.shutdown_grace_s) or self.shutdown_grace_s < 0:
            raise ValueError("Shutdown grace must be finite and nonnegative")


@dataclass
class RecoveryReport:
    requeued: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


@dataclass
class _PendingStart:
    operation_id: str
    attempt: int | None = None
    retry_delay_s: float = 0.05


# Control signal named by the runner's public interface (#39).
class OperationCancelled(Exception):  # noqa: N818
    """The store has recorded a cancellation request."""


class _InvalidStageNameError(ValueError):
    """The stage name cannot appear in a contract result."""


class StageContext:
    def __init__(
        self, store: OperationStore, record: OperationRecord, provenance_sink: ProvenanceSink
    ) -> None:
        self._store = store
        self._record = record
        self.provenance = ProvenanceRecorder(record.operation_id, record.request, provenance_sink)

    async def stage(self, name: str, done: int, total: int) -> None:
        """Persist a stage boundary and check cancellation on both sides of the write."""
        await self.checkpoint()
        if STAGE_NAME.fullmatch(name) is None:
            raise _InvalidStageNameError("Stage name does not match the operation contract")
        progress = Progress(done=done, total=total)
        self._record.stage = name
        self._record.progress = progress
        await self._store.update(self._record)
        await self.checkpoint()

    async def checkpoint(self) -> None:
        """Raise on cancellation without changing progress."""
        await self._check_cancelled()

    async def _check_cancelled(self) -> None:
        current = await self._store.get(self._record.operation_id)
        if current is None:
            raise RuntimeError("Running operation is missing from the store")
        if current.cancel_requested or current.status == "cancelled":
            raise OperationCancelled


Pipeline = Callable[[OperationRecord, StageContext], Awaitable[TerminalOutcome]]


class OperationRunner:
    def __init__(
        self,
        store: OperationStore,
        pipelines: Mapping[str, Pipeline],
        config: RunnerConfig,
        *,
        provenance_sink: ProvenanceSink | None = None,
    ) -> None:
        self._store = store
        self._pipelines = pipelines
        self._config = config
        self._provenance_sink = (
            provenance_sink if provenance_sink is not None else InMemoryProvenanceSink()
        )
        self._queue: asyncio.Queue[_PendingStart] = asyncio.Queue()
        self._scheduled: set[str] = set()
        self._workers: list[asyncio.Task[None]] = []
        self._terminal_writes: dict[str, asyncio.Task[None]] = {}

    async def start(self) -> None:
        if not self._workers:
            self._workers = [
                asyncio.create_task(self._worker()) for _ in range(self._config.workers)
            ]

    def schedule(self, operation_id: str) -> None:
        if operation_id not in self._scheduled and operation_id not in self._terminal_writes:
            self._scheduled.add(operation_id)
            self._queue.put_nowait(_PendingStart(operation_id))

    async def drain(self) -> None:
        await self._queue.join()
        while self._terminal_writes:
            await asyncio.wait(tuple(self._terminal_writes.values()))

    async def stop(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._config.shutdown_grace_s
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

        writes = self._terminal_writes.copy()
        if writes:
            _, pending = await asyncio.wait(writes.values(), timeout=max(0, deadline - loop.time()))
            for operation_id, task in writes.items():
                if task in pending:
                    logger.error(
                        "Shutdown grace expired writing operation %s; recover on restart",
                        operation_id,
                    )
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def recover(self) -> RecoveryReport:
        """Reschedule persisted work left by a previous process at startup."""
        report = RecoveryReport()
        for record in await self._store.list_unfinished():
            if (
                record.operation_id in self._scheduled
                or record.operation_id in self._terminal_writes
            ):
                continue
            running = record.status == "running"
            exhausted = running and record.attempts >= self._config.max_attempts
            requeue = running and not exhausted
            if requeue:
                record.status = "queued"
            if requeue or STAGE_NAME.fullmatch(record.stage) is None:
                # Repair the stored stage too: the store uses it when a cancel wins a write.
                record.stage = "requeued"
                await self._store.update(record)
            if exhausted:
                await self._fail_interrupted(record)
                report.failed.append(record.operation_id)
                continue
            self.schedule(record.operation_id)
            report.requeued.append(record.operation_id)
        return report

    async def _fail_interrupted(self, record: OperationRecord) -> None:
        finalize(record, failed(ErrorCode.UNAVAILABLE, "interrupted repeatedly"))
        await asyncio.shield(self._start_terminal_write(record))

    def _start_terminal_write(
        self, record: OperationRecord, recorder: ProvenanceRecorder | None = None
    ) -> asyncio.Task[None]:
        task = asyncio.create_task(self._write_terminal(record, recorder))
        self._terminal_writes[record.operation_id] = task
        task.add_done_callback(lambda _: self._terminal_writes.pop(record.operation_id))
        return task

    async def _write_terminal(
        self, record: OperationRecord, recorder: ProvenanceRecorder | None
    ) -> None:
        await self._retry_terminal_write(record)
        if recorder is not None:
            await recorder.flush()

    async def _retry_terminal_write(self, record: OperationRecord) -> None:
        delay = min(self._config.terminal_write_base_delay_s, _STORE_RETRY_MAX_DELAY_S)
        while True:
            try:
                await self._store.update(record)
                return
            except Exception:
                logger.warning(
                    "Terminal write failed for operation %s; retrying",
                    record.operation_id,
                    exc_info=True,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, _STORE_RETRY_MAX_DELAY_S)

    async def _worker(self) -> None:
        while True:
            pending = await self._queue.get()
            requeued = False
            try:
                try:
                    record = await self._claim(pending)
                except (ConnectionError, TimeoutError):
                    logger.warning(
                        "Store unavailable starting operation %s; retrying", pending.operation_id
                    )
                    await asyncio.sleep(pending.retry_delay_s)
                    pending.retry_delay_s = min(_STORE_RETRY_MAX_DELAY_S, 2 * pending.retry_delay_s)
                    # Give already queued work a turn while retaining this ID's schedule guard.
                    self._queue.put_nowait(pending)
                    requeued = True
                    continue
                if record is not None and record.status not in TERMINAL_STATUSES:
                    await self._run_claimed(record)
            except Exception:
                logger.exception("Could not process operation %s", pending.operation_id)
            finally:
                if not requeued:
                    self._scheduled.discard(pending.operation_id)
                self._queue.task_done()

    async def _claim(self, pending: _PendingStart) -> OperationRecord | None:
        record = await self._store.get(pending.operation_id)
        if record is None or record.status in TERMINAL_STATUSES:
            return None
        if record.status == "running" and record.attempts == pending.attempt:
            # This worker's update committed before its acknowledgement or reread failed.
            return record
        if record.attempts >= self._config.max_attempts:
            await self._fail_interrupted(record)
            return None
        record.status = "running"
        record.started_at = utc_now()
        record.attempts += 1
        pending.attempt = record.attempts
        await self._store.update(record)
        return await self._store.get(pending.operation_id)

    async def _run_claimed(self, record: OperationRecord) -> None:
        if record.cancel_requested:
            self._finish_pipeline(record, None)
            await asyncio.shield(self._start_terminal_write(record))
        else:
            await self._run_pipeline(record)

    def _finish_pipeline(
        self,
        record: OperationRecord,
        child: asyncio.Task[TerminalOutcome] | None,
        recorder: ProvenanceRecorder | None = None,
    ) -> None:
        try:
            if record.cancel_requested:
                raise OperationCancelled
            if child is None:
                raise TimeoutError
            outcome = child.result()
        except OperationCancelled:
            outcome = TerminalOutcome("cancelled")
        except TimeoutError:
            outcome = failed(ErrorCode.TIMEOUT, "Operation exceeded its timeout")
        except ModelError:
            outcome = failed(ErrorCode.UNAVAILABLE, "Model unavailable")
        except _InvalidStageNameError:
            outcome = failed(ErrorCode.INVALID_OUTPUT, "Invalid pipeline stage")
        except InvalidModelSeedError:
            outcome = failed(ErrorCode.INVALID_OUTPUT, "Invalid model seed")
        except (ContractViolation, StructuredOutputError):
            outcome = failed(ErrorCode.INVALID_OUTPUT, "Pipeline produced invalid output")
        except (Exception, asyncio.CancelledError):
            # Pipeline exceptions can include raw model output in validation diagnostics.
            logger.error("Internal pipeline error", extra={"operation_id": record.operation_id})
            outcome = failed(ErrorCode.INTERNAL, "internal pipeline error")

        if not isinstance(outcome, TerminalOutcome):
            outcome = failed(ErrorCode.INVALID_OUTPUT, "Pipeline returned an invalid outcome")
        if recorder is not None:
            outcome = replace(
                outcome,
                provenance=recorder.result_provenance(outcome.provenance, output=outcome.output),
            )
        finalize(record, outcome)

    async def _run_pipeline(self, record: OperationRecord) -> None:
        loop = asyncio.get_running_loop()
        timeout = self._config.timeouts.get(record.operation_type)
        deadline = loop.time() + timeout if timeout is not None else float("inf")
        finished_at = float("inf")
        ctx = StageContext(self._store, record, self._provenance_sink)

        async def invoke() -> TerminalOutcome:
            nonlocal finished_at
            try:
                if timeout is None:
                    raise RuntimeError("Missing operation timeout")
                pipeline = self._pipelines[record.operation_type]
                return await pipeline(record, ctx)
            finally:
                finished_at = loop.time()

        child = asyncio.create_task(invoke())
        worker = asyncio.current_task()
        try:
            # Keep the child outcome available when the worker is interrupted.
            await asyncio.wait_for(asyncio.shield(child), timeout=timeout)
        except asyncio.CancelledError:
            if worker is not None and worker.cancelling():
                if child.done() and finished_at < deadline:
                    self._finish_pipeline(record, child, ctx.provenance)
                    self._start_terminal_write(record, ctx.provenance)  # stop() waits for this.
                else:
                    child.cancel()
                    await asyncio.gather(child, return_exceptions=True)
                raise
        except Exception:
            # Map a finished child's exception below, after checking the deadline.
            pass

        if finished_at < deadline:
            self._finish_pipeline(record, child, ctx.provenance)
        else:
            child.cancel()
            await asyncio.gather(child, return_exceptions=True)
            self._finish_pipeline(record, None, ctx.provenance)
        await asyncio.shield(self._start_terminal_write(record, ctx.provenance))
