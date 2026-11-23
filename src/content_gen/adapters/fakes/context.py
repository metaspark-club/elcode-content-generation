"""Offline, brand-scoped context snapshots from the vendored fixtures."""

import json
from pathlib import Path

from elcode_contracts import ContextSnapshot

from content_gen.contracts.shared import validate_shared
from content_gen.ports.context import SnapshotNotFoundError

_FIXTURES = Path(__file__).resolve().parents[4] / "contracts" / "fixtures" / "context_snapshot"


class FixtureContextPort:
    def __init__(self) -> None:
        self._snapshots: dict[tuple[str, str], ContextSnapshot] = {}
        for path in sorted(_FIXTURES.glob("*.json")):
            payload = json.loads(path.read_bytes())
            validate_shared("context-snapshot", payload)
            snapshot = ContextSnapshot.model_validate(payload)
            self._snapshots[snapshot.brand_id.root, snapshot.snapshot_id.root] = snapshot

    async def load(self, brand_id: str, snapshot_id: str) -> ContextSnapshot:
        try:
            return self._snapshots[brand_id, snapshot_id].model_copy(deep=True)
        except KeyError as exc:
            raise SnapshotNotFoundError("Snapshot not found for the requested brand") from exc
