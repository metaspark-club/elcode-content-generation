"""Measure text for poster fit checks (#76)."""

from typing import Protocol


class FontMetricsPort(Protocol):
    def text_width(
        self,
        text: str,
        *,
        family: str,
        weight: int,
        size: float,
        font_asset_id: str | None,
        italic: bool = False,
    ) -> float:
        """Advance width of one line of text, in artboard units."""
        ...
