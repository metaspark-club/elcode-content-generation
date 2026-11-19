"""Atomic in-memory implementation of the replaceable operations store port."""

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from typing import Protocol
from uuid import uuid4

from content_gen.operations.models import TERMINAL_STATUSES, OperationRecord, utc_now


# The public exception name is required by the OperationStore interface (#37).
class IdempotencyConflict(ValueError):  # noqa: N818
    """A request ID already belongs to a different input hash."""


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

    async def update(self, record: OperationRecord) -> None: ...

    async def request_cancel(self, operation_id: str) -> OperationRecord | None: ...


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
                if existing.input_hash != input_hash:
                    raise IdempotencyConflict("Request ID already used with a different input hash")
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

    async def update(self, record: OperationRecord) -> None:
        async with self._lock:
            existing = self._records[record.operation_id]
            updated = deepcopy(record)
            # A stale executor copy must not lose a concurrent cancellation request.
            updated.cancel_requested |= existing.cancel_requested
            updated.updated_at = utc_now()
            self._records[record.operation_id] = updated

    async def request_cancel(self, operation_id: str) -> OperationRecord | None:
        async with self._lock:
            record = self._records.get(operation_id)
            if record is not None and record.status not in TERMINAL_STATUSES:
                record.cancel_requested = True
                record.updated_at = utc_now()
            return deepcopy(record)
