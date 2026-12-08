"""Deterministic font metrics for offline poster QA (#76)."""

from dataclasses import dataclass

from content_gen.pipelines.visuals.text_layout import CHAR_WIDTH_EM, approximate_width


@dataclass(frozen=True)
class ApproxFontMetrics:
    char_width_em: float = CHAR_WIDTH_EM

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
        return approximate_width(text, weight, size, self.char_width_em)
