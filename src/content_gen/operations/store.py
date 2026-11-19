"""Atomic in-memory implementation of the replaceable operations store port."""

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from typing import Protocol
from uuid import uuid4

from content_gen.api.errors import ErrorCode
from content_gen.contracts import ContractViolation, validate_payload
from content_gen.operations.models import TERMINAL_STATUSES, OperationRecord, utc_now
from content_gen.operations.stubs import failure_result, finalize_result, result_schema


# The public exception name is required by the OperationStore interface (#37).
class IdempotencyConflict(ValueError):  # noqa: N818
    """A request ID already belongs to different input, brand, or operation type."""


class OperationStore(Protocol):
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

    async def request_cancel(self, operation_id: str) -> tuple[OperationRecord | None, bool]:
        """Return (record, accepted); queued work is finalized atomically."""
        ...


def finalize_cancellation(record: OperationRecord, existing: OperationRecord) -> None:
    """Preserve valid incoming provenance when the stored cancel flag wins a commit."""
    result = failure_result(
        existing, ErrorCode.CANCELLED, "Operation was cancelled", status="cancelled"
    )
    provenance = record.result.get("provenance") if record.result is not None else None
    if provenance is not None:
        candidate = {**result, "provenance": provenance}
        try:
            validate_payload(result_schema(record.operation_type), candidate)
        except ContractViolation:
            pass  # Invalid incoming metadata cannot override a cancellation.
        else:
            result = candidate
    finalize_result(record, result)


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
            return deepcopy(self._records.get(operation_id))

    async def list_unfinished(self) -> list[OperationRecord]:
        async with self._lock:
            records = sorted(
                (
                    record
                    for record in self._records.values()
                    if record.status in ("queued", "running")
                ),
                key=lambda record: (record.created_at, record.operation_id),
            )
            return deepcopy(records)

    async def update(self, record: OperationRecord) -> None:
        async with self._lock:
            existing = self._records[record.operation_id]
            if existing.status == "cancelled" or (
                existing.status in TERMINAL_STATUSES and record.status not in TERMINAL_STATUSES
            ):
                return
            updated = deepcopy(record)
            updated.cancel_requested |= existing.cancel_requested
            if existing.cancel_requested and updated.status in TERMINAL_STATUSES:
                finalize_cancellation(updated, existing)
            updated.updated_at = utc_now()
            self._records[record.operation_id] = updated

    async def request_cancel(self, operation_id: str) -> tuple[OperationRecord | None, bool]:
        async with self._lock:
            record = self._records.get(operation_id)
            if record is None or record.status in TERMINAL_STATUSES:
                return deepcopy(record), False
            record.cancel_requested = True
            if record.status == "queued":
                finalize_cancellation(record, record)
            record.updated_at = utc_now()
            return deepcopy(record), True
