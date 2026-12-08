"""Read and write image objects by storage key (#74 / #90)."""

from pathlib import PureWindowsPath
from typing import Protocol


def is_object_key(key: str) -> bool:
    """Check that a key can be used as a relative path in shared local storage."""
    return not (
        "\\" in key
        or ":" in key
        or "\x00" in key
        or any(
            not part or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
            for part in key.split("/")
        )
    )


class ObjectStorePort(Protocol):
    async def get(self, key: str) -> bytes: ...


class ObjectWriterPort(Protocol):
    async def put(self, key: str, data: bytes, content_type: str) -> None: ...
