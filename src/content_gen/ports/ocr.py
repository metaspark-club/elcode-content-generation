"""Text recognition for locally measured visual signals (#74)."""

from typing import Protocol


class OcrPort(Protocol):
    async def read_text(self, key: str, image: bytes) -> str:
        """Return recognized text, or the empty string if none was found."""
        ...
