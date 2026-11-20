"""Scripted OCR for offline vision checks; never interprets image bytes."""

from collections.abc import Mapping


class FakeOcr:
    def __init__(self, texts_by_key: Mapping[str, str] | None = None) -> None:
        self.texts_by_key = dict(texts_by_key or {})
        self.calls: list[str] = []

    async def read_text(self, key: str, image: bytes) -> str:
        self.calls.append(key)
        return self.texts_by_key.get(key, "")
