"""Durable OperationStore with transactional idempotency and cancellation."""

import asyncio
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from typing import Self, cast
from uuid import UUID, uuid4

from sqlalchemy import ColumnElement, Connection, Engine, RowMapping, create_engine, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout

from content_gen.operations.caption_result import CAPTION_AUDIT_RECEIPTS, carried_audit_receipts
from content_gen.operations.models import (
    TERMINAL_STATUSES,
    OperationRecord,
    OperationStatus,
    Progress,
    TerminalOutcome,
    TerminalStatus,
    utc_now,
)
from content_gen.operations.outcome import repair_invalid_success
from content_gen.operations.store import IdempotencyConflict, finalize_cancellation, prepare_update
from content_gen.persistence.tables import operation_results, operations

_RECORDS = select(operations, operation_results.c.result, operation_results.c.error).select_from(
    operations.outerjoin(operation_results)
)
_CURRENT_REQUEST = operations.c.request.contains({"schema_version": 2})


@contextmanager
def _translate_store_errors() -> Iterator[None]:
    """Expose retryable database I/O failures through the store port."""
    try:
        yield
    except PoolTimeout as exc:
        raise TimeoutError("Operation store connection pool timed out") from exc
    except DBAPIError as exc:
        # psycopg may have no SQLSTATE when opening a connection or losing the socket.
        state = getattr(exc.orig, "sqlstate", None)
        if (
            exc.connection_invalidated
            or (state is None and isinstance(exc, (OperationalError, InterfaceError)))
            # Connection, transaction rollback, and resource exhaustion SQLSTATE classes.
            or (isinstance(state, str) and state.startswith(("08", "40", "53")))
            # Lock / statement timeouts and server shutdown or startup.
            or state in {"55P03", "57014", "57P01", "57P02", "57P03"}
        ):
            raise ConnectionError("Operation store temporarily unavailable") from exc
        raise


def _parse_operation_id(value: str) -> UUID | None:
    try:
        key = UUID(value)
    except ValueError:
        return None
    return key if str(key) == value else None


def _state_values(record: OperationRecord) -> dict[str, object]:
    return {
        "status": record.status,
        "stage": record.stage,
        "progress_done": record.progress.done,
        "progress_total": record.progress.total,
        "warnings": [],
        "needs_input": [],
        "cancel_requested": record.cancel_requested,
        "updated_at": record.updated_at,
        "started_at": record.started_at,
        "completed_at": record.completed_at,
        "attempts": record.attempts,
    }


def _to_record(row: RowMapping) -> OperationRecord:
    status = cast(OperationStatus, row["status"])
    stored = row["result"] if isinstance(row["result"], dict) else {}
    outcome = None
    if status in TERMINAL_STATUSES:
        outcome = TerminalOutcome(
            cast(TerminalStatus, status),
            output=cast(dict[str, object] | None, stored.get("output")),
            error=cast(dict[str, object] | None, row["error"]),
            provenance=cast(dict[str, object], stored.get("provenance", {})),
        )
    return OperationRecord(
        operation_id=str(row["operation_id"]),
        request_id=cast(str, row["request_id"]),
        input_hash=cast(str, row["input_hash"]),
        operation_type=cast(str, row["operation_type"]),
        brand_id=cast(str, row["brand_id"]),
        request=cast(dict[str, object], row["request"]),
        status=status,
        stage=cast(str, row["stage"]),
        progress=Progress(
            done=cast(int, row["progress_done"]), total=cast(int, row["progress_total"])
        ),
        outcome=outcome,
        cancel_requested=cast(bool, row["cancel_requested"]),
        created_at=cast(datetime, row["created_at"]),
        updated_at=cast(datetime, row["updated_at"]),
        started_at=cast(datetime | None, row["started_at"]),
        completed_at=cast(datetime | None, row["completed_at"]),
        attempts=cast(int, row["attempts"]),
    )


def _read(
    conn: Connection, criterion: ColumnElement[bool], *, lock: bool = False
) -> OperationRecord | None:
    if lock:
        locked = conn.execute(
            select(operations.c.operation_id).where(criterion).with_for_update()
        ).scalar_one_or_none()
        if locked is None:
            return None
    # After waiting on a row lock, use a new statement so the joined result is
    # read from the same committed version as the locked operation.
    row = conn.execute(_RECORDS.where(criterion)).mappings().one_or_none()
    return None if row is None else _to_record(row)


def _write(conn: Connection, operation_id: UUID, record: OperationRecord) -> None:
    record.updated_at = utc_now()
    conn.execute(
        operations.update()
        .where(operations.c.operation_id == operation_id)
        .values(_state_values(record))
    )
    outcome = record.outcome
    if outcome is None:
        conn.execute(
            operation_results.delete().where(operation_results.c.operation_id == operation_id)
        )
    else:
        output = outcome.output
        if (
            record.operation_type == "content.generate_captions"
            and output is not None
            and (receipts := carried_audit_receipts(output))
        ):
            output = {**output, CAPTION_AUDIT_RECEIPTS: receipts}
        stmt = insert(operation_results).values(
            operation_id=operation_id,
            result={"output": output, "provenance": outcome.provenance},
            error=outcome.error,
        )
        conn.execute(
            stmt.on_conflict_do_update(
                index_elements=[operation_results.c.operation_id],
                set_={"result": stmt.excluded.result, "error": stmt.excluded.error},
            )
        )


class PostgresOperationStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    @classmethod
    def from_url(cls, url: str) -> Self:
        # READ COMMITTED lets a SELECT after a conflicting INSERT see the winner.
        return cls(
            create_engine(
                url,
                pool_pre_ping=True,
                isolation_level="READ COMMITTED",
                hide_parameters=True,
                connect_args={"options": "-c lock_timeout=5000 -c statement_timeout=15000"},
            )
        )

    def close(self) -> None:
        self._engine.dispose()

    async def create_or_get(
        self,
        request_id: str,
        input_hash: str,
        operation_type: str,
        brand_id: str,
        request: Mapping[str, object],
    ) -> tuple[OperationRecord, bool]:
        return await asyncio.to_thread(
            self._create_or_get, request_id, input_hash, operation_type, brand_id, request
        )

    def _create_or_get(
        self,
        request_id: str,
        input_hash: str,
        operation_type: str,
        brand_id: str,
        request: Mapping[str, object],
    ) -> tuple[OperationRecord, bool]:
        operation_id = uuid4()
        record = OperationRecord(
            operation_id=str(operation_id),
            request_id=request_id,
            input_hash=input_hash,
            operation_type=operation_type,
            brand_id=brand_id,
            request=deepcopy(dict(request)),
        )
        with self._engine.begin() as conn:
            inserted = conn.execute(
                insert(operations)
                .values(
                    {
                        **_state_values(record),
                        "operation_id": operation_id,
                        "request_id": record.request_id,
                        "input_hash": record.input_hash,
                        "operation_type": record.operation_type,
                        "brand_id": record.brand_id,
                        "request": record.request,
                        "created_at": record.created_at,
                    }
                )
                .on_conflict_do_nothing(index_elements=[operations.c.request_id])
                .returning(operations.c.operation_id)
            ).scalar_one_or_none()
            if inserted is not None:
                return record, True
            existing = _read(conn, operations.c.request_id == request_id)
            if existing is None:
                raise RuntimeError("Operation disappeared after request ID conflict")
            if (
                existing.input_hash != input_hash
                or existing.brand_id != brand_id
                or existing.operation_type != operation_type
                or existing.request.get("schema_version") != request.get("schema_version")
            ):
                raise IdempotencyConflict("Request ID already used with different input or scope")
            return existing, False

    async def get(self, operation_id: str) -> OperationRecord | None:
        key = _parse_operation_id(operation_id)
        if key is None:
            return None
        with _translate_store_errors():
            return await asyncio.to_thread(self._get, key)

    def _get(self, operation_id: UUID) -> OperationRecord | None:
        with self._engine.connect() as conn:
            return _read(conn, (operations.c.operation_id == operation_id) & _CURRENT_REQUEST)

    async def list_unfinished(self) -> list[OperationRecord]:
        return await asyncio.to_thread(self._list_unfinished)

    def _list_unfinished(self) -> list[OperationRecord]:
        statement = _RECORDS.where(
            _CURRENT_REQUEST, operations.c.status.in_(("queued", "running"))
        ).order_by(operations.c.created_at, operations.c.operation_id)
        with self._engine.connect() as conn:
            return [_to_record(row) for row in conn.execute(statement).mappings()]

    async def update(self, record: OperationRecord) -> None:
        with _translate_store_errors():
            await asyncio.to_thread(self._update, record)

    async def update_if_current(self, expected: OperationRecord, record: OperationRecord) -> None:
        with _translate_store_errors():
            await asyncio.to_thread(self._update, record, expected)

    def _update(self, record: OperationRecord, expected: OperationRecord | None = None) -> None:
        operation_id = _parse_operation_id(record.operation_id)
        if operation_id is None:
            raise KeyError(record.operation_id)
        with self._engine.begin() as conn:
            existing = _read(
                conn, (operations.c.operation_id == operation_id) & _CURRENT_REQUEST, lock=True
            )
            if existing is None:
                raise KeyError(record.operation_id)
            if expected is not None and (
                existing.status != expected.status
                or existing.attempts != expected.attempts
                or existing.started_at != expected.started_at
            ):
                return
            updated = prepare_update(existing, record)
            if updated is not None:
                _write(conn, operation_id, updated)

    async def repair_invalid_result(self, operation_id: str) -> OperationRecord | None:
        key = _parse_operation_id(operation_id)
        if key is None:
            return None
        return await asyncio.to_thread(self._repair_invalid_result, key)

    def _repair_invalid_result(self, operation_id: UUID) -> OperationRecord | None:
        with self._engine.begin() as conn:
            record = _read(
                conn, (operations.c.operation_id == operation_id) & _CURRENT_REQUEST, lock=True
            )
            if record is not None and repair_invalid_success(record):
                _write(conn, operation_id, record)
            return record

    async def request_cancel(self, operation_id: str) -> tuple[OperationRecord | None, bool]:
        key = _parse_operation_id(operation_id)
        if key is None:
            return None, False
        return await asyncio.to_thread(self._request_cancel, key)

    def _request_cancel(self, operation_id: UUID) -> tuple[OperationRecord | None, bool]:
        with self._engine.begin() as conn:
            record = _read(
                conn, (operations.c.operation_id == operation_id) & _CURRENT_REQUEST, lock=True
            )
            if record is None or record.status in TERMINAL_STATUSES:
                return record, False
            record.cancel_requested = True
            if record.status == "queued":
                finalize_cancellation(record)
            _write(conn, operation_id, record)
            return record, True
