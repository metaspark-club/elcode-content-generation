"""Read and write image objects by storage key (#74 / #90)."""

from typing import Protocol


class ObjectStorePort(Protocol):
    async def get(self, key: str) -> bytes: ...


class ObjectWriterPort(Protocol):
    async def put(self, key: str, data: bytes, content_type: str) -> None: ...
