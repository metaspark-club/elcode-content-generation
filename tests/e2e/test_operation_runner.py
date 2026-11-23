"""Operation runner scenarios (#39; decisions #13 and #28).

The runner picks up queued operations, runs one pipeline per operation type under
a soft timeout, checks cancellation between stages, and recovers interrupted work
on restart. A crash never leaves an operation silently lost or stuck in RUNNING.
"""

import asyncio
import json
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import cast
from uuid import UUID, uuid5

import pytest

from content_gen.operations.models import OperationRecord, TerminalOutcome
from content_gen.operations.runner import (
    OperationRunner,
    Pipeline,
    RunnerConfig,
    StageContext,
)
from content_gen.operations.store import InMemoryOperationStore, OperationStore
from content_gen.operations.stubs import run_stub
from content_gen.ports import ModelError

FIXTURE = Path(__file__).resolve().parents[2] / "contracts" / "fixtures" / "generate_captions"
REQ = cast(dict[str, object], json.loads((FIXTURE / "happy_path.request.json").read_text("utf-8")))
OP = "content.generate_captions"


async def _submit(store: OperationStore, n: int = 0) -> OperationRecord:
    request = {**REQ, "request_id": str(uuid5(UUID(str(REQ["request_id"])), str(n)))}
    record, _ = await store.create_or_get(
        str(request["request_id"]), str(REQ["input_hash"]), OP, str(REQ["brand_id"]), request
    )
    return record


async def _final(store: OperationStore, operation_id: str) -> OperationRecord:
    record = await store.get(operation_id)
    assert record is not None
    return record


def _runner(
    store: OperationStore, pipeline: Pipeline, *, timeout: float = 5.0, workers: int = 2
) -> OperationRunner:
    return OperationRunner(
        store,
        {OP: pipeline},
        RunnerConfig(workers=workers, timeouts={OP: timeout}, max_attempts=2),
    )


async def _run_one(store: OperationStore, runner: OperationRunner, record: OperationRecord) -> None:
    await runner.start()
    try:
        runner.schedule(record.operation_id)
        await asyncio.wait_for(runner.drain(), timeout=5)
    finally:
        await runner.stop()


# --- pipelines -------------------------------------------------------------------

calls: list[str] = []


async def two_stage_ok(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
    calls.append("start")
    await ctx.stage("strategist", 1, 2)
    calls.append("after-1")
    await ctx.stage("copywriter", 2, 2)
    calls.append("after-2")
    return run_stub(record)


# --- scenario rows ---------------------------------------------------------------

Scenario = Callable[[OperationStore], Coroutine[None, None, None]]


async def happy_path(store: OperationStore) -> None:
    """#39/#28: persist stages and a valid result. #160: preserve caption audit receipts."""
    seen: list[tuple[str, int, int]] = []
    record = await _submit(store)
    expected = run_stub(record)

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        await ctx.stage("strategist", 1, 2)
        live = await _final(store, record.operation_id)
        seen.append((live.stage, live.progress.done, live.progress.total))
        assert live.status == "running"
        return expected

    await _run_one(store, _runner(store, pipeline), record)
    final = await _final(store, record.operation_id)
    assert final.status == "succeeded"
    assert final.outcome is not None
    assert final.outcome.receipts == expected.receipts
    assert seen == [("strategist", 1, 2)]
    assert final.attempts == 1


async def cancel_mid_run(store: OperationStore) -> None:
    """#39/#38: cancellation is checked between stages; later stages never run."""
    calls.clear()

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        await store.request_cancel(record.operation_id)
        return await two_stage_ok(record, ctx)

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline), record)
    final = await _final(store, record.operation_id)
    assert final.status == "cancelled"
    assert calls == ["start"]


async def soft_timeout(store: OperationStore) -> None:
    """#28: past the soft timeout the operation fails with a nonretryable timeout."""

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        await asyncio.sleep(2)
        return run_stub(record)

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline, timeout=0.05), record)
    final = await _final(store, record.operation_id)
    assert final.status == "failed"
    assert final.error is not None
    assert final.error["code"] == "timeout"
    assert final.error["retryable"] is False


async def pipeline_crash(store: OperationStore) -> None:
    """#39: an unexpected exception ends FAILED (retryable), never stuck RUNNING."""

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        raise RuntimeError("boom")

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline), record)
    final = await _final(store, record.operation_id)
    assert final.status == "failed"
    assert final.error is not None
    assert final.error["code"] == "internal"
    assert "boom" not in json.dumps(final.error)


async def transport_retries_exhausted(store: OperationStore) -> None:
    """#39: a retryable model error that survives transport retries is unavailable."""

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        raise ModelError("endpoint down", retryable=True)

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline), record)
    final = await _final(store, record.operation_id)
    assert final.status == "failed"
    assert final.error is not None
    assert final.error["code"] == "unavailable"
    assert final.error["retryable"] is True


async def cancelled_while_queued_is_skipped(store: OperationStore) -> None:
    """#38/#39: a queued operation cancelled before pickup never runs."""
    calls.clear()
    record = await _submit(store)
    await store.request_cancel(record.operation_id)
    await _run_one(store, _runner(store, two_stage_ok), record)
    final = await _final(store, record.operation_id)
    assert final.status == "cancelled"
    assert calls == []


async def restart_while_queued(store: OperationStore) -> None:
    """#39: queued work left by a previous process is picked up by recover()."""
    record = await _submit(store)
    runner = _runner(store, two_stage_ok)
    await runner.start()
    try:
        report = await runner.recover()
        await asyncio.wait_for(runner.drain(), timeout=5)
    finally:
        await runner.stop()
    assert report.requeued == [record.operation_id]
    assert (await _final(store, record.operation_id)).status == "succeeded"


async def restart_while_running(store: OperationStore) -> None:
    """#39: work interrupted while RUNNING is requeued once and completes."""
    record = await _submit(store)
    record.status = "running"
    record.stage = "strategist"
    record.attempts = 1
    await store.update(record)
    runner = _runner(store, two_stage_ok)
    await runner.start()
    try:
        report = await runner.recover()
        await asyncio.wait_for(runner.drain(), timeout=5)
    finally:
        await runner.stop()
    final = await _final(store, record.operation_id)
    assert report.requeued == [record.operation_id]
    assert final.status == "succeeded"
    assert final.attempts == 2


async def poison_operation(store: OperationStore) -> None:
    """#39: an operation interrupted max_attempts times fails instead of looping."""
    calls.clear()
    record = await _submit(store)
    record.status = "running"
    record.attempts = 2
    await store.update(record)
    runner = _runner(store, two_stage_ok)
    await runner.start()
    try:
        report = await runner.recover()
        await asyncio.wait_for(runner.drain(), timeout=5)
    finally:
        await runner.stop()
    final = await _final(store, record.operation_id)
    assert report.failed == [record.operation_id]
    assert final.status == "failed"
    assert final.error is not None
    assert final.error["code"] == "unavailable"
    assert calls == []


async def bounded_concurrency(store: OperationStore) -> None:
    """#39: the worker pool never runs more operations at once than configured."""
    active = 0
    peak = 0

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return run_stub(record)

    records = [await _submit(store, n) for n in range(5)]
    runner = _runner(store, pipeline, workers=2)
    await runner.start()
    try:
        for record in records:
            runner.schedule(record.operation_id)
        await asyncio.wait_for(runner.drain(), timeout=5)
    finally:
        await runner.stop()
    finals = [await _final(store, r.operation_id) for r in records]
    assert all(f.status == "succeeded" for f in finals)
    assert peak == 2


async def pipeline_raises_cancelled(store: OperationStore) -> None:
    """#39 review: cancellation from a pipeline must not take the worker down."""
    first, second = await _submit(store), await _submit(store, 1)

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        if record.operation_id == first.operation_id:
            raise asyncio.CancelledError("private cancellation detail")
        return run_stub(record)

    runner = _runner(store, pipeline, workers=1)
    await runner.start()
    try:
        runner.schedule(first.operation_id)
        runner.schedule(second.operation_id)
        await asyncio.wait_for(runner.drain(), timeout=5)
    finally:
        await runner.stop()
    failed = await _final(store, first.operation_id)
    assert failed.status == "failed"
    assert failed.error is not None
    assert failed.error["code"] == "internal"
    assert "private cancellation detail" not in json.dumps(failed.error)
    assert (await _final(store, second.operation_id)).status == "succeeded"


async def terminal_write_retried(_store: OperationStore) -> None:
    """#39 review: shutdown waits for a terminal write retry without repeating the pipeline."""
    entered_write = asyncio.Event()
    finish_first_write = asyncio.Event()
    runs = 0

    class FlakyStore(InMemoryOperationStore):
        async def update(self, record: OperationRecord) -> None:
            if record.status == "succeeded" and not entered_write.is_set():
                entered_write.set()
                await finish_first_write.wait()
                raise OSError("transient write failure")
            await super().update(record)

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        nonlocal runs
        runs += 1
        return run_stub(record)

    store = FlakyStore()
    record = await _submit(store)
    runner = _runner(store, pipeline, workers=1)
    await runner.start()
    try:
        runner.schedule(record.operation_id)
        await asyncio.wait_for(entered_write.wait(), timeout=5)
    finally:
        stopping = asyncio.create_task(runner.stop())
        finish_first_write.set()
        await asyncio.wait_for(stopping, timeout=5)
    assert (await _final(store, record.operation_id)).status == "succeeded"
    assert runs == 1


async def terminal_write_outage(_store: OperationStore) -> None:
    """#39 review: drain() waits out a store outage; the result is kept, never rerun."""
    failures = 0
    runs = 0

    class OutageStore(InMemoryOperationStore):
        async def update(self, record: OperationRecord) -> None:
            nonlocal failures
            if record.status == "succeeded" and failures < 4:
                failures += 1
                raise OSError("database unavailable")
            await super().update(record)

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        nonlocal runs
        runs += 1
        return run_stub(record)

    store = OutageStore()
    record = await _submit(store)
    runner = OperationRunner(
        store,
        {OP: pipeline},
        RunnerConfig(workers=1, timeouts={OP: 5.0}, terminal_write_base_delay_s=0.01),
    )
    await runner.start()
    try:
        runner.schedule(record.operation_id)
        await asyncio.wait_for(runner.drain(), timeout=5)
        assert failures == 4
        assert (await _final(store, record.operation_id)).status == "succeeded"
    finally:
        await runner.stop()
    assert runs == 1


async def stop_after_pipeline_finished(store: OperationStore) -> None:
    """#39 review: a result that finished on time survives an immediate stop()."""
    finished = asyncio.Event()

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        result = run_stub(record)
        finished.set()
        return result

    record = await _submit(store)
    runner = _runner(store, pipeline, workers=1)
    await runner.start()
    runner.schedule(record.operation_id)
    await asyncio.wait_for(finished.wait(), timeout=5)
    await runner.stop()
    assert (await _final(store, record.operation_id)).status == "succeeded"


async def pipeline_self_cancels(store: OperationStore) -> None:
    """#39 review: a pipeline cancelling its own task fails alone; the worker survives."""
    first, second = await _submit(store), await _submit(store, 1)

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        if record.operation_id == first.operation_id:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            await asyncio.sleep(0)
        return run_stub(record)

    runner = _runner(store, pipeline, workers=1)
    await runner.start()
    try:
        runner.schedule(first.operation_id)
        runner.schedule(second.operation_id)
        await asyncio.wait_for(runner.drain(), timeout=5)
    finally:
        await runner.stop()
    assert (await _final(store, first.operation_id)).status == "failed"
    assert (await _final(store, second.operation_id)).status == "succeeded"


async def invalid_stage_name(store: OperationStore) -> None:
    """#39 review: a contract-invalid stage cannot enter the stored progress or result."""

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        await ctx.stage("strategist", 1, 2)
        await ctx.stage("copy-edit", 2, 2)
        return run_stub(record)

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline), record)
    final = await _final(store, record.operation_id)
    assert final.status == "failed"
    assert final.stage == "strategist"
    assert final.error is not None
    assert final.error["code"] == "invalid_output"


async def late_result_after_timeout(store: OperationStore) -> None:
    """#39 review: deadline expiry wins over a result returned after cancellation."""
    pending = asyncio.Event()

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        try:
            await pending.wait()
        except asyncio.CancelledError:
            return run_stub(record)
        raise AssertionError("The pending stage should only end on timeout")

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline, timeout=0.05), record)
    final = await _final(store, record.operation_id)
    assert final.status == "failed"
    assert final.error is not None
    assert final.error["code"] == "timeout"


async def cancel_before_stage_write(store: OperationStore) -> None:
    """#39 review: a known cancellation prevents even writing the next stage name."""

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        await ctx.stage("strategist", 1, 2)
        await store.request_cancel(record.operation_id)
        await ctx.stage("copywriter", 2, 2)
        return run_stub(record)

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline), record)
    final = await _final(store, record.operation_id)
    assert final.status == "cancelled"
    assert final.stage == "strategist"


async def cancel_during_stage_write(_store: OperationStore) -> None:
    """#39 review: cancellation during a stage write prevents running that stage."""
    ran_stage = False

    class CancellingStore(InMemoryOperationStore):
        async def update(self, record: OperationRecord) -> None:
            await super().update(record)
            if record.status == "running" and record.stage == "strategist":
                await self.request_cancel(record.operation_id)

    async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
        nonlocal ran_stage
        await ctx.stage("strategist", 1, 2)
        ran_stage = True
        await ctx.stage("copywriter", 2, 2)
        return run_stub(record)

    store = CancellingStore()
    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline), record)
    final = await _final(store, record.operation_id)
    assert final.status == "cancelled"
    assert final.stage == "strategist"
    assert not ran_stage


@pytest.mark.parametrize(
    "fault",
    [
        "startup-read",
        "lost-ack",
        "cancel-after-lost-ack",
        "competing-startup-claim",
        "startup-write-exhausted",
    ],
)
def test_startup_store_recovery(fault: str) -> None:
    """#155 / #160: retry only your own claim within a budget and honor cancellation."""

    first_write_failed = asyncio.Event()

    class InterruptedStore(InMemoryOperationStore):
        interrupted = False

        async def get(self, operation_id: str) -> OperationRecord | None:
            record = await super().get(operation_id)
            if (
                fault == "startup-read"
                and not self.interrupted
                and record
                and record.status == "running"
            ):
                self.interrupted = True
                raise ConnectionError("read failed after committing the running state")
            return record

        async def update(self, record: OperationRecord) -> None:
            if fault == "startup-write-exhausted" and record.status == "running":
                raise TimeoutError("startup writes keep timing out")
            if (
                fault == "competing-startup-claim"
                and not self.interrupted
                and record.status == "running"
            ):
                self.interrupted = True
                first_write_failed.set()
                raise ConnectionError("first runner's claim failed before commit")
            await super().update(record)
            if fault != "startup-read" and not self.interrupted and record.status == "running":
                self.interrupted = True
                if fault == "cancel-after-lost-ack":
                    await self.request_cancel(record.operation_id)
                raise ConnectionError("lost acknowledgement of committed update")

    async def scenario() -> None:
        store = InterruptedStore()
        calls.clear()
        record = await _submit(store)
        first = _runner(store, two_stage_ok)
        if fault == "competing-startup-claim":
            entered, release = asyncio.Event(), asyncio.Event()

            async def winner(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
                entered.set()
                await release.wait()
                return await two_stage_ok(record, ctx)

            second = _runner(store, winner)
            try:
                await first.recover()
                await first.start()
                await asyncio.wait_for(first_write_failed.wait(), timeout=5)
                await second.recover()
                await second.start()
                await asyncio.wait_for(entered.wait(), timeout=5)
                await asyncio.wait_for(first.drain(), timeout=5)
                release.set()
                await asyncio.wait_for(second.drain(), timeout=5)
            finally:
                await first.stop()
                await second.stop()
        else:
            await _run_one(store, first, record)
        final = await _final(store, record.operation_id)
        if fault == "startup-write-exhausted":
            assert final.status == "failed"
            assert final.error is not None
            assert final.error["code"] == "unavailable"
            assert final.attempts == 0
            assert calls == []
            return
        cancelled = fault == "cancel-after-lost-ack"
        assert final.status == ("cancelled" if cancelled else "succeeded")
        assert final.attempts == 1
        assert calls == ([] if cancelled else ["start", "after-1", "after-2"])

    asyncio.run(scenario())


SCENARIOS: list[tuple[str, Scenario]] = [
    ("happy-path", happy_path),
    ("cancel-mid-run", cancel_mid_run),
    ("soft-timeout", soft_timeout),
    ("pipeline-crash", pipeline_crash),
    ("transport-retries-exhausted", transport_retries_exhausted),
    ("cancelled-while-queued-is-skipped", cancelled_while_queued_is_skipped),
    ("restart-while-queued", restart_while_queued),
    ("restart-while-running", restart_while_running),
    ("poison-operation", poison_operation),
    ("bounded-concurrency", bounded_concurrency),
    ("pipeline-raises-cancelled", pipeline_raises_cancelled),
    ("terminal-write-retried", terminal_write_retried),
    ("terminal-write-outage", terminal_write_outage),
    ("stop-after-pipeline-finished", stop_after_pipeline_finished),
    ("pipeline-self-cancels", pipeline_self_cancels),
    ("invalid-stage-name", invalid_stage_name),
    ("late-result-after-timeout", late_result_after_timeout),
    ("cancel-before-stage-write", cancel_before_stage_write),
    ("cancel-during-stage-write", cancel_during_stage_write),
]


@pytest.mark.parametrize("scenario", [pytest.param(fn, id=name) for name, fn in SCENARIOS])
def test_runner_scenario(scenario: Scenario) -> None:
    store = InMemoryOperationStore()
    asyncio.run(scenario(store))
