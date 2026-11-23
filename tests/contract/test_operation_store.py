"""OperationStore contract (#38): every store implementation behaves identically.

Rows run against the in-memory store and against PostgreSQL. Restart rows need a
durable store and run against PostgreSQL only. PostgreSQL comes from
CONTENT_GEN_TEST_DATABASE_URL (a throwaway database: tables are truncated).
"""

import asyncio
import json
import os
from collections.abc import Callable, Coroutine, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, text

from content_gen.operations.models import OperationRecord, Progress, utc_now
from content_gen.operations.serialization import status_body
from content_gen.operations.store import IdempotencyConflict, InMemoryOperationStore, OperationStore
from content_gen.operations.stubs import run_stub, with_stub_provenance
from content_gen.persistence import PostgresOperationStore, upgrade_database
from content_gen.persistence.tables import metadata

pytestmark = pytest.mark.xdist_group("postgres")

DB_URL = os.environ.get("CONTENT_GEN_TEST_DATABASE_URL")
TABLES = ("operations", "operation_results", "llm_calls", "image_jobs")

if DB_URL is None and os.environ.get("CI"):
    raise RuntimeError("CI must set CONTENT_GEN_TEST_DATABASE_URL; store tests may not skip")

needs_db = pytest.mark.skipif(DB_URL is None, reason="CONTENT_GEN_TEST_DATABASE_URL not set")


@dataclass
class Harness:
    """Builds stores; `restart()` returns a fresh store over the same durable state."""

    make: Callable[[], OperationStore]
    durable: bool
    opened: list[OperationStore]

    def store(self) -> OperationStore:
        store = self.make()
        self.opened.append(store)
        return store

    def restart(self, store: OperationStore) -> OperationStore:
        if isinstance(store, PostgresOperationStore):
            store.close()
        return self.store()


@pytest.fixture(scope="session")
def migrated_db() -> str:
    assert DB_URL is not None
    upgrade_database(DB_URL)
    return DB_URL


def _truncate(url: str) -> None:
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE"))
    engine.dispose()


@pytest.fixture(params=["memory", pytest.param("postgres", marks=needs_db)])
def harness(request: pytest.FixtureRequest) -> Iterator[Harness]:
    if request.param == "memory":
        yield Harness(make=InMemoryOperationStore, durable=False, opened=[])
        return
    url: str = request.getfixturevalue("migrated_db")
    _truncate(url)
    h = Harness(make=lambda: PostgresOperationStore.from_url(url), durable=True, opened=[])
    yield h
    for store in h.opened:
        if isinstance(store, PostgresOperationStore):
            store.close()


FIXTURE = Path(__file__).resolve().parents[2] / "contracts" / "fixtures" / "generate_captions"
REQ = cast(
    dict[str, object],
    json.loads((FIXTURE / "happy_path.request.json").read_text("utf-8")),
)
RID, HASH, BRAND = str(REQ["request_id"]), str(REQ["input_hash"]), str(REQ["brand_id"])


async def _create(
    store: OperationStore, *, input_hash: str = HASH, brand: str = BRAND
) -> tuple[OperationRecord, bool]:
    return await store.create_or_get(RID, input_hash, "content.generate_captions", brand, REQ)


async def _run(store: OperationStore, record: OperationRecord) -> OperationRecord:
    record.status = "running"
    record.stage = "c1_plan"
    record.progress = Progress(done=1, total=4)
    record.started_at = utc_now()
    await store.update(record)
    got = await store.get(record.operation_id)
    assert got is not None
    return got


async def _succeed(store: OperationStore, record: OperationRecord) -> None:
    record.status = "succeeded"
    record.stage = "done"
    record.progress = Progress(done=4, total=4)
    record.outcome = with_stub_provenance(record, run_stub(record))
    assert record.outcome.output is not None
    record.outcome.output["warnings"] = ["thin_voice", "héllo ✓"]
    record.completed_at = utc_now()
    await store.update(record)


# --- Scenario rows ---------------------------------------------------------------


async def duplicate_submit(h: Harness) -> None:
    """#38: same request_id + same input_hash returns the existing operation."""
    store = h.store()
    first, created = await _create(store)
    again, created_again = await _create(store)
    assert (created, created_again) == (True, False)
    assert again.operation_id == first.operation_id


async def conflicting_submit(h: Harness) -> None:
    """#38: same request_id with a different hash, brand or type is a conflict (409)."""
    store = h.store()
    await _create(store)
    with pytest.raises(IdempotencyConflict):
        await _create(store, input_hash="0" * 64)
    with pytest.raises(IdempotencyConflict):
        await _create(store, brand="other-brand")
    with pytest.raises(IdempotencyConflict):
        await store.create_or_get(RID, HASH, "content.clarify", BRAND, REQ)


async def concurrent_duplicate_submits(h: Harness) -> None:
    """#38: racing submits of one request create exactly one operation."""
    store = h.store()
    results = await asyncio.gather(*(_create(store) for _ in range(10)))
    assert sum(created for _, created in results) == 1
    assert len({record.operation_id for record, _ in results}) == 1


async def cancel_queued(h: Harness) -> None:
    """#38: cancelling queued work finalizes it immediately; a second cancel is refused."""
    store = h.store()
    record, _ = await _create(store)
    cancelled, accepted = await store.request_cancel(record.operation_id)
    assert accepted
    assert cancelled is not None
    assert cancelled.status == "cancelled"
    assert cancelled.completed_at is not None
    assert cancelled.error is None
    _, accepted_again = await store.request_cancel(record.operation_id)
    assert not accepted_again


async def cancel_mid_run(h: Harness) -> None:
    """#38: cancellation is recorded while running and wins over a later success commit."""
    store = h.store()
    record, _ = await _create(store)
    running = await _run(store, record)
    seen, accepted = await store.request_cancel(record.operation_id)
    assert accepted
    assert seen is not None
    assert seen.status == "running"
    assert seen.cancel_requested
    await _succeed(store, running)  # the pipeline has not seen the cancel yet
    final = await store.get(record.operation_id)
    assert final is not None
    assert final.status == "cancelled"
    assert final.error is None
    assert final.stage == "c1_plan"
    assert status_body(final)["progress_percent"] == 25


async def stale_progress_after_cancel(h: Harness) -> None:
    """#38 / #147: a stale progress update cannot clear or advance a pending cancellation."""
    store = h.store()
    record, _ = await _create(store)
    running = await _run(store, record)
    _, accepted = await store.request_cancel(record.operation_id)
    assert accepted
    assert not running.cancel_requested
    running.progress = Progress(done=2, total=4)
    await store.update(running)
    progressed = await store.get(record.operation_id)
    assert progressed is not None
    assert progressed.progress == Progress(done=1, total=4)
    assert progressed.cancel_requested
    await _succeed(store, running)
    final = await store.get(record.operation_id)
    assert final is not None
    assert final.status == "cancelled"


async def cancelled_is_frozen(h: Harness) -> None:
    """#38: a stale terminal update cannot change a cancelled record or its timestamp."""
    store = h.store()
    record, _ = await _create(store)
    _, accepted = await store.request_cancel(record.operation_id)
    assert accepted
    cancelled = await store.get(record.operation_id)
    assert cancelled is not None
    assert cancelled.status == "cancelled"
    await _succeed(store, record)
    assert await store.get(record.operation_id) == cancelled


async def cancel_vs_commit_race(h: Harness) -> None:
    """#38 / #147: a success update waits for the locked cancellation and keeps its progress."""
    assert DB_URL is not None
    store = h.store()
    record, _ = await _create(store)
    running = await _run(store, record)
    engine = create_engine(DB_URL)
    params = {"id": running.operation_id}
    task: asyncio.Task[None] | None = None
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "SELECT operation_id FROM operations WHERE operation_id = CAST(:id AS uuid) "
                    "FOR UPDATE"
                ),
                params,
            ).scalar_one()
            task = asyncio.create_task(_succeed(store, running))
            done, _ = await asyncio.wait({task}, timeout=0.3)
            assert not done
            conn.execute(
                text(
                    "UPDATE operations SET cancel_requested = true "
                    "WHERE operation_id = CAST(:id AS uuid)"
                ),
                params,
            )
    finally:
        engine.dispose()
        if task is not None:
            await asyncio.wait_for(task, timeout=1)
    final = await store.get(record.operation_id)
    assert final is not None
    assert final.status == "cancelled"
    assert final.stage == "c1_plan"
    assert status_body(final)["progress_percent"] == 25


async def terminal_is_final(h: Harness) -> None:
    """#38: a terminal operation is never moved back to a non-terminal state."""
    store = h.store()
    record, _ = await _create(store)
    running = await _run(store, record)
    await _succeed(store, running)
    running.status = "running"
    await store.update(running)
    final = await store.get(record.operation_id)
    assert final is not None
    assert final.status == "succeeded"


async def round_trip(h: Harness) -> None:
    """#38: every OperationRecord field survives storage unchanged."""
    store = h.store()
    record, _ = await _create(store)
    running = await _run(store, record)
    await _succeed(store, running)
    final = await store.get(record.operation_id)
    assert final is not None
    expected = running
    expected.updated_at = final.updated_at
    assert final == expected
    assert final.created_at.tzinfo is not None
    assert final.request == REQ


async def unknown_operation(h: Harness) -> None:
    """#38: unknown ids return None instead of raising."""
    store = h.store()
    assert await store.get("00000000-0000-0000-0000-000000000000") is None
    assert await store.request_cancel("00000000-0000-0000-0000-000000000000") == (None, False)
    record, _ = await _create(store)
    alias = f"{{{record.operation_id}}}"
    assert await store.get(alias) is None
    assert await store.request_cancel(alias) == (None, False)
    record.operation_id = alias
    with pytest.raises(KeyError):
        await store.update(record)


async def restart_while_queued(h: Harness) -> None:
    """#38: after a restart a queued operation is still queued, and resubmitting the
    same request (unknown-timeout recovery) returns the same operation."""
    store = h.store()
    record, _ = await _create(store)
    store = h.restart(store)
    got = await store.get(record.operation_id)
    assert got is not None
    assert got.status == "queued"
    again, created = await _create(store)
    assert not created
    assert again.operation_id == record.operation_id


async def restart_while_running(h: Harness) -> None:
    """#38: a running operation and its recorded cancel survive a restart; the
    cancel still wins when the work is finally committed."""
    store = h.store()
    record, _ = await _create(store)
    running = await _run(store, record)
    await store.request_cancel(record.operation_id)
    store = h.restart(store)
    got = await store.get(record.operation_id)
    assert got is not None
    assert got.status == "running"
    assert got.cancel_requested
    assert got.stage == "c1_plan"
    assert got.progress == Progress(done=1, total=4)
    await _succeed(store, running)
    final = await store.get(record.operation_id)
    assert final is not None
    assert final.status == "cancelled"


async def attempts_survive_restart(h: Harness) -> None:
    """#39 review: recovery can read the persisted attempt count after restarting."""
    store = h.store()
    record, _ = await _create(store)
    running = await _run(store, record)
    running.attempts = 2
    await store.update(running)
    store = h.restart(store)
    recovered = await store.list_unfinished()
    assert [item.operation_id for item in recovered] == [record.operation_id]
    assert recovered[0].status == "running"
    assert recovered[0].attempts == 2


SCENARIOS: list[tuple[str, Callable[[Harness], Coroutine[None, None, None]], bool]] = [
    ("duplicate-submit", duplicate_submit, False),
    ("conflicting-submit", conflicting_submit, False),
    ("concurrent-duplicate-submits", concurrent_duplicate_submits, False),
    ("cancel-queued", cancel_queued, False),
    ("cancel-mid-run", cancel_mid_run, False),
    ("stale-progress-after-cancel", stale_progress_after_cancel, False),
    ("cancelled-is-frozen", cancelled_is_frozen, False),
    ("cancel-vs-commit-race", cancel_vs_commit_race, True),
    ("terminal-is-final", terminal_is_final, False),
    ("round-trip", round_trip, False),
    ("unknown-operation", unknown_operation, False),
    ("restart-while-queued", restart_while_queued, True),
    ("restart-while-running", restart_while_running, True),
    ("attempts-survive-restart", attempts_survive_restart, True),
]


@pytest.mark.parametrize(
    ("scenario", "needs_durable"),
    [pytest.param(fn, durable, id=name) for name, fn, durable in SCENARIOS],
)
def test_store_contract(
    harness: Harness,
    scenario: Callable[[Harness], Coroutine[None, None, None]],
    needs_durable: bool,
) -> None:
    if needs_durable and not harness.durable:
        pytest.skip("restart needs a durable store")
    asyncio.run(scenario(harness))


@needs_db
def test_migrations_create_tables(migrated_db: str) -> None:
    """#38: Alembic head creates the four tables without drifting from runtime metadata."""
    engine = create_engine(migrated_db)
    with engine.connect() as conn:
        names = set(
            conn.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = current_schema()")
            ).scalars()
        )
        differences = compare_metadata(MigrationContext.configure(conn), metadata)
    engine.dispose()
    assert set(TABLES) <= names
    assert not differences
