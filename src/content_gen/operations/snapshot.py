"""Resolve a pinned snapshot without crossing operation brand boundaries."""

from collections.abc import Mapping
from typing import cast

from content_gen.ports.context import ContextPort, SnapshotNotFoundError

from .models import OperationRecord


class SnapshotInputError(ValueError):
    """The request does not identify a snapshot for this brand."""


async def load_pinned_snapshot(
    record: OperationRecord, context: ContextPort
) -> Mapping[str, object]:
    snapshot_id = cast(str | None, record.request.get("snapshot_id"))
    snapshot = cast(Mapping[str, object] | None, record.request.get("context"))
    if snapshot is None:
        if snapshot_id is None:
            raise SnapshotInputError("Provide a snapshot reference or inline context")
        try:
            loaded = await context.load(record.brand_id, snapshot_id)
        except SnapshotNotFoundError as exc:
            raise SnapshotInputError("Snapshot not found for the requested brand") from exc
        snapshot = loaded.model_dump(mode="json", by_alias=True, exclude_unset=True)
    if snapshot.get("brand_id") != record.brand_id:
        raise SnapshotInputError("Snapshot brand does not match the request")
    if snapshot_id is not None and snapshot.get("snapshot_id", snapshot_id) != snapshot_id:
        raise SnapshotInputError("Snapshot ID does not match the request")
    return snapshot
