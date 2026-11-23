"""Atomic in-memory implementation of the replaceable operations store port."""

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Protocol
from uuid import uuid4

from content_gen.operations.models import (
    TERMINAL_STATUSES,
    OperationRecord,
    TerminalOutcome,
    utc_now,
)
from content_gen.operations.outcome import finalize, invalidate_output, repair_invalid_success


# The public exception name is required by the OperationStore interface (#37).
class IdempotencyConflict(ValueError):  # noqa: N818
    """A request ID already belongs to different input, brand, or operation type."""


class OperationStore(Protocol):
    """Transient I/O failures from get and update raise ConnectionError or TimeoutError."""

    async def create_or_get(
        self,
        request_id: str,
        input_hash: str,
        operation_type: str,
        brand_id: str,
        request: Mapping[str, object],
    ) -> tuple[OperationRecord, bool]:
        """Return existing on matching ID/hash; raise IdempotencyConflict on mismatch."""
        ...

    async def get(self, operation_id: str) -> OperationRecord | None: ...

    async def list_unfinished(self) -> list[OperationRecord]:
        """Return queued and running operations, oldest first."""
        ...

    async def update(self, record: OperationRecord) -> None:
        """Persist state, atomically honoring cancellation before a terminal commit."""
        ...

    async def repair_invalid_result(self, operation_id: str) -> OperationRecord | None:
        """Recheck and repair a previously stored inconsistent v2 success atomically."""
        ...

    async def request_cancel(self, operation_id: str) -> tuple[OperationRecord | None, bool]:
        """Return (record, accepted); queued work is finalized atomically."""
        ...


def finalize_cancellation(record: OperationRecord, outcome: TerminalOutcome | None = None) -> None:
    """Preserve incoming provenance when the stored cancel flag wins a commit."""
    finalize(
        record,
        TerminalOutcome("cancelled", provenance=deepcopy(outcome.provenance) if outcome else {}),
    )


def prepare_update(existing: OperationRecord, incoming: OperationRecord) -> OperationRecord | None:
    """Merge a worker update with the submission and cancellation under the store lock."""
    if existing.status in TERMINAL_STATUSES:
        return None
    if existing.cancel_requested:
        if incoming.status not in TERMINAL_STATUSES:
            return None
        cancelled = deepcopy(existing)
        finalize_cancellation(cancelled, incoming.outcome)
        return cancelled
    updated = replace(
        deepcopy(incoming),
        request_id=existing.request_id,
        input_hash=existing.input_hash,
        operation_type=existing.operation_type,
        brand_id=existing.brand_id,
        request=existing.request,
        created_at=existing.created_at,
    )
    if updated.status in TERMINAL_STATUSES:
        if updated.outcome is None or updated.outcome.state != updated.status:
            invalidate_output(updated)
        else:
            finalize(updated, updated.outcome)
    return updated


class InMemoryOperationStore:
    def __init__(self) -> None:
        self._records: dict[str, OperationRecord] = {}
        self._request_ids: dict[str, str] = {}
        self._lock = asyncio.Lock()

    async def create_or_get(
        self,
        request_id: str,
        input_hash: str,
        operation_type: str,
        brand_id: str,
        request: Mapping[str, object],
    ) -> tuple[OperationRecord, bool]:
        async with self._lock:
            if request_id in self._request_ids:
                existing = self._records[self._request_ids[request_id]]
                if (
                    existing.input_hash != input_hash
                    or existing.brand_id != brand_id
                    or existing.operation_type != operation_type
                    or existing.request.get("schema_version") != request.get("schema_version")
                ):
                    raise IdempotencyConflict(
                        "Request ID already used with different input or scope"
                    )
                return deepcopy(existing), False
            record = OperationRecord(
                operation_id=str(uuid4()),
                request_id=request_id,
                input_hash=input_hash,
                operation_type=operation_type,
                brand_id=brand_id,
                request=deepcopy(dict(request)),
            )
            self._records[record.operation_id] = record
            self._request_ids[request_id] = record.operation_id
            return deepcopy(record), True

    async def get(self, operation_id: str) -> OperationRecord | None:
        async with self._lock:
            record = self._records.get(operation_id)
            if record is None or record.request.get("schema_version") != 2:
                return None
            return deepcopy(record)

    async def list_unfinished(self) -> list[OperationRecord]:
        async with self._lock:
            records = sorted(
                (
                    record
                    for record in self._records.values()
                    if record.status in ("queued", "running")
                    and record.request.get("schema_version") == 2
                ),
                key=lambda record: (record.created_at, record.operation_id),
            )
            return deepcopy(records)

    async def update(self, record: OperationRecord) -> None:
        async with self._lock:
            updated = prepare_update(self._records[record.operation_id], record)
            if updated is not None:
                updated.updated_at = utc_now()
                self._records[record.operation_id] = updated

    async def repair_invalid_result(self, operation_id: str) -> OperationRecord | None:
        async with self._lock:
            record = self._records.get(operation_id)
            if record is None or record.request.get("schema_version") != 2:
                return None
            if repair_invalid_success(record):
                record.updated_at = utc_now()
            return deepcopy(record)

    async def request_cancel(self, operation_id: str) -> tuple[OperationRecord | None, bool]:
        async with self._lock:
            record = self._records.get(operation_id)
            if record is None or record.request.get("schema_version") != 2:
                return None, False
            if record.status in TERMINAL_STATUSES:
                return deepcopy(record), False
            record.cancel_requested = True
            if record.status == "queued":
                finalize_cancellation(record)
            record.updated_at = utc_now()
            return deepcopy(record), True
