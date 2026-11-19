"""Offline, brand-scoped context snapshots from the vendored fixtures."""

import json
from pathlib import Path

from content_gen.contracts import ContextSnapshot, parse

_FIXTURES = Path(__file__).resolve().parents[4] / "contracts" / "fixtures" / "context_snapshot"


class SnapshotNotFoundError(LookupError):
    """No context snapshot exists for the requested brand and reference."""


class FixtureContextPort:
    def __init__(self) -> None:
        self._snapshots: dict[tuple[str, str], ContextSnapshot] = {}
        for path in sorted(_FIXTURES.glob("*.json")):
            snapshot = parse(ContextSnapshot, json.loads(path.read_bytes()))
            # The ElCode references in the work order and contract use the snapshot_ prefix.
            snapshot_id = f"snapshot_{path.stem}" if path.stem.startswith("elcode_") else path.stem
            self._snapshots[snapshot.brand_id, snapshot_id] = snapshot

    async def load(self, brand_id: str, snapshot_id: str) -> ContextSnapshot:
        try:
            return self._snapshots[brand_id, snapshot_id].model_copy(deep=True)
        except KeyError as exc:
            raise SnapshotNotFoundError("Snapshot not found for the requested brand") from exc
