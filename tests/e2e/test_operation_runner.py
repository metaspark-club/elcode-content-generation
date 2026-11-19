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

import pytest

from content_gen.operations.models import OperationRecord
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
OP = "generate_captions"


async def _submit(store: OperationStore, n: int = 0) -> OperationRecord:
    request = {**REQ, "request_id": f"{REQ['request_id']}-{n}"}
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


async def two_stage_ok(record: OperationRecord, ctx: StageContext) -> dict[str, object]:
    calls.append("start")
    await ctx.stage("strategist", 1, 2)
    calls.append("after-1")
    await ctx.stage("copywriter", 2, 2)
    calls.append("after-2")
    return run_stub(record)


# --- scenario rows ---------------------------------------------------------------

Scenario = Callable[[OperationStore], Coroutine[None, None, None]]


async def happy_path(store: OperationStore) -> None:
    """#39/#28: stages are persisted while running; the result is contract-valid."""
    seen: list[tuple[str, int, int]] = []

    async def pipeline(record: OperationRecord, ctx: StageContext) -> dict[str, object]:
        await ctx.stage("strategist", 1, 2)
        live = await _final(store, record.operation_id)
        seen.append((live.stage, live.progress.done, live.progress.total))
        assert live.status == "running"
        return run_stub(record)

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline), record)
    final = await _final(store, record.operation_id)
    assert final.status == "succeeded"
    assert seen == [("strategist", 1, 2)]
    assert final.attempts == 1


async def cancel_mid_run(store: OperationStore) -> None:
    """#39/#38: cancellation is checked between stages; later stages never run."""
    calls.clear()

    async def pipeline(record: OperationRecord, ctx: StageContext) -> dict[str, object]:
        await store.request_cancel(record.operation_id)
        return await two_stage_ok(record, ctx)

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline), record)
    final = await _final(store, record.operation_id)
    assert final.status == "cancelled"
    assert calls == ["start"]


async def soft_timeout(store: OperationStore) -> None:
    """#28: past the soft timeout the operation fails with a retryable timeout."""

    async def pipeline(record: OperationRecord, ctx: StageContext) -> dict[str, object]:
        await asyncio.sleep(2)
        return run_stub(record)

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline, timeout=0.05), record)
    final = await _final(store, record.operation_id)
    assert final.status == "failed"
    assert final.error is not None
    assert final.error["code"] == "timeout"
    assert final.error["retryable"] is True


async def pipeline_crash(store: OperationStore) -> None:
    """#39: an unexpected exception ends FAILED (retryable), never stuck RUNNING."""

    async def pipeline(record: OperationRecord, ctx: StageContext) -> dict[str, object]:
        raise RuntimeError("boom")

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline), record)
    final = await _final(store, record.operation_id)
    assert final.status == "failed"
    assert final.error is not None
    assert final.error["code"] == "model_unavailable"
    assert "boom" not in json.dumps(final.error)


async def transport_retries_exhausted(store: OperationStore) -> None:
    """#39: a retryable model error that survives transport retries is model_unavailable."""

    async def pipeline(record: OperationRecord, ctx: StageContext) -> dict[str, object]:
        raise ModelError("endpoint down", retryable=True)

    record = await _submit(store)
    await _run_one(store, _runner(store, pipeline), record)
    final = await _final(store, record.operation_id)
    assert final.status == "failed"
    assert final.error is not None
    assert final.error["code"] == "model_unavailable"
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
    assert final.error["code"] == "model_unavailable"
    assert calls == []


async def bounded_concurrency(store: OperationStore) -> None:
    """#39: the worker pool never runs more operations at once than configured."""
    active = 0
    peak = 0

    async def pipeline(record: OperationRecord, ctx: StageContext) -> dict[str, object]:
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
]


@pytest.mark.parametrize("scenario", [pytest.param(fn, id=name) for name, fn in SCENARIOS])
def test_runner_scenario(scenario: Scenario) -> None:
    store = InMemoryOperationStore()
    asyncio.run(scenario(store))
