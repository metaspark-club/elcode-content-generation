"""Read image objects by storage key (#74)."""

from typing import Protocol


class ObjectStorePort(Protocol):
    async def get(self, key: str) -> bytes: ...
