"""Check that an embedded snapshot belongs to the submitted operation."""

from collections.abc import Mapping

from content_gen.prompts.blocks.core import mapping, records


class SnapshotInputError(ValueError):
    """The submitted snapshot or its identity is invalid."""


def snapshot_provenance(snapshot: Mapping[str, object]) -> dict[str, object] | None:
    if not snapshot:
        return None
    return {
        "package_version": snapshot.get("package_version"),
        "content_hash": f"sha256:{snapshot.get('content_hash')}",
    }


def load_pinned_snapshot(request: Mapping[str, object]) -> Mapping[str, object]:
    snapshot = mapping(mapping(request.get("input")).get("snapshot"))
    if not snapshot or snapshot.get("brand_id") != request.get("brand_id"):
        raise SnapshotInputError("Snapshot brand does not match the request")
    if snapshot.get("snapshot_id") != request.get("snapshot_id"):
        raise SnapshotInputError("Snapshot ID does not match the request")
    exemplars = records(snapshot.get("exemplars"))
    if exemplars:
        positive = sum(row["polarity"] == "+" for row in exemplars)
        if not 2 <= positive <= 3 or len(exemplars) - positive > 1:
            raise SnapshotInputError(
                "Snapshot exemplars require two or three positive examples and at most one negative"
            )
    return snapshot
