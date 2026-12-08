"""Local storage for image evaluation artifacts (#90)."""

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from content_gen.ports.object_store import ObjectStorePort, ObjectWriterPort


class LocalObjectStore:
    """Read and atomically replace objects under a local directory."""

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    def _path(self, key: str) -> Path:
        parts = key.split("/")
        if (
            "\\" in key
            or ":" in key
            or "\x00" in key
            or any(
                not part or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
                for part in parts
            )
        ):
            raise ValueError("Invalid object key")
        path = self._root.joinpath(*parts).resolve()
        if path == self._root or not path.is_relative_to(self._root):
            raise ValueError("Invalid object key")
        return path

    def _read(self, key: str) -> bytes:
        path = self._path(key)
        if not path.is_file():
            raise KeyError(key)
        try:
            return path.read_bytes()
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            raise KeyError(key) from None

    async def get(self, key: str) -> bytes:
        return await asyncio.to_thread(self._read, key)

    def _write(self, key: str, data: bytes) -> None:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
            os.replace(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        # Complete the local commit inline so a cancelled job cannot leave a writing thread.
        self._write(key, data)


_reader: type[ObjectStorePort] = LocalObjectStore
_writer: type[ObjectWriterPort] = LocalObjectStore


def _encode_key_part(part: str) -> str:
    encoded = quote(part, safe="")
    if not encoded:
        return "%"
    if encoded.endswith("."):
        encoded = encoded[:-1] + "%2E"
    if PureWindowsPath(encoded).is_reserved():
        encoded = f"%{ord(encoded[0]):02X}{encoded[1:]}"
    return encoded


@dataclass(frozen=True)
class EncodedLocalObjectStore:
    """Share raw receipt keys across processes on Windows and POSIX."""

    store: LocalObjectStore

    @staticmethod
    def _encode(key: str) -> str:
        return "/".join(_encode_key_part(part) for part in key.split("/"))

    async def get(self, key: str) -> bytes:
        return await self.store.get(self._encode(key))

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        await self.store.put(self._encode(key), data, content_type)
