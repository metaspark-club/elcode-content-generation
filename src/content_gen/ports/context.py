"""Brand-scoped access to validated context snapshots."""

from typing import Protocol

from content_gen.contracts import ContextSnapshot


class SnapshotNotFoundError(LookupError):
    """No context snapshot exists for the requested brand and reference."""


class ContextPort(Protocol):
    async def load(self, brand_id: str, snapshot_id: str) -> ContextSnapshot:
        """Load only for the requested brand; validate raw payloads with contracts.parse."""
        ...
