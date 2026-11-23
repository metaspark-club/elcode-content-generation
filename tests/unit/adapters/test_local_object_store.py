"""Local object storage keys and reads (#90 / #161)."""

import asyncio
from pathlib import Path

import pytest

from content_gen.adapters.real.local_object_store import LocalObjectStore


@pytest.mark.parametrize("key", ["../x", "/abs", "C:/x", "a\\b", "a//b", ""])
def test_local_store_rejects_unsafe_keys(tmp_path: Path, key: str) -> None:
    """#90 / #161: writes and reads reject paths outside the relative POSIX key contract."""

    async def run() -> None:
        store = LocalObjectStore(tmp_path)
        with pytest.raises(ValueError, match="Invalid object key"):
            await store.put(key, b"image", "image/png")
        with pytest.raises(ValueError, match="Invalid object key"):
            await store.get(key)

    asyncio.run(run())


def test_local_store_round_trip(tmp_path: Path) -> None:
    """#90 / #161: stored images are readable by key, and missing objects raise KeyError."""

    async def run() -> None:
        store = LocalObjectStore(tmp_path / "objects")
        key = "brand/run/image.png"
        with pytest.raises(KeyError):
            await store.get(key)
        await store.put(key, b"image", "image/png")
        assert await store.get(key) == b"image"
        await store.put(key, b"replacement", "image/png")
        assert await store.get(key) == b"replacement"
        assert list((tmp_path / "objects" / "brand" / "run").iterdir()) == [
            tmp_path / "objects" / key
        ]

    asyncio.run(run())
