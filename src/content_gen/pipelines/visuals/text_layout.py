"""Poster text fit on artboard pixels, shared by V0, composition and QA."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, floor
from typing import Literal

from content_gen.contracts.generated.internal.poster_template_schema import Bbox, TextSlot
from content_gen.ports.font_metrics import FontMetricsPort

MIN_FONT_SIZE = 24
CHIP_X = 16
CHIP_Y = 10
CHAR_WIDTH_EM = 0.55


def approximate_width(text: str, weight: int, size: float, base: float = CHAR_WIDTH_EM) -> float:
    # The service has no browser font engine. Budget extra width for capitals and heavy faces.
    capitals = sum(char.isupper() for char in text)
    return size * (len(text) * (base + max(0, weight - 400) * 0.00002) + capitals * 0.045)


def text_box(box: Bbox, *, backed: bool) -> Bbox:
    if not backed:
        return box
    return Bbox.model_construct(
        x=box.x + CHIP_X, y=box.y + CHIP_Y, w=box.w - 2 * CHIP_X, h=box.h - 2 * CHIP_Y
    )


def copy_geometry(slot: TextSlot) -> tuple[Bbox, int]:
    # Even a slot without an explicit chip may need one for contrast over a photo.
    box = text_box(slot.bbox, backed=bool(slot.colour_role or slot.backing_colour_role))
    height = max(MIN_FONT_SIZE, slot.font_size_min) * slot.line_height
    return box, min(slot.max_lines, floor(box.h / height))


@dataclass(frozen=True)
class TextStyle:
    weight: int
    case: Literal["none", "upper"] = "none"
    spacing: float = 0
    family: str = ""
    asset_id: str | None = None
    italic: bool = False

    def measure(
        self, size: float, metrics: FontMetricsPort | None = None
    ) -> Callable[[str], float]:
        def width(line: str) -> float:
            display = line.upper() if self.case == "upper" else line
            advance = (
                approximate_width(display, self.weight, size)
                if metrics is None
                else metrics.text_width(
                    display,
                    family=self.family,
                    weight=self.weight,
                    size=size,
                    font_asset_id=self.asset_id,
                    italic=self.italic,
                )
            )
            return max(0, advance + len(display) * self.spacing)

        return width


def slot_style(slot: TextSlot) -> TextStyle:
    weight = slot.weight or (700 if slot.font_role == "headline" else 400)
    return TextStyle(weight, slot.case or "none", slot.letter_spacing or 0)


def wrap(text: str, width: int, measure: Callable[[str], float]) -> list[str]:
    """Mirror the canvas word wrapping, including hard breaks and repeated whitespace."""
    lines: list[str] = []
    for paragraph in re.split(r"\r\n?|\n|\u2028|\u2029", text):
        line = spaces = ""
        has_word = False
        for match in re.finditer(r"\s+|\S+", paragraph):
            token = match[0]
            if token.isspace():
                spaces = token
                continue
            if has_word and measure(line + spaces + token) > width:
                lines.append(line + spaces[1:])
                line = spaces = ""
            line += spaces + token
            spaces = ""
            has_word = True
        lines.append(line + spaces)
    return lines


def fits(
    lines: list[str], box: Bbox, measure: Callable[[str], float], max_lines: int, height: float
) -> bool:
    return (
        len(lines) <= max_lines
        and len(lines) * height <= box.h
        and all(measure(line) <= box.w for line in lines)
    )


def fit_text(
    text: str,
    slot: TextSlot,
    box: Bbox,
    style: TextStyle,
    metrics: FontMetricsPort | None = None,
    *,
    line_height: float | None = None,
) -> tuple[float, list[str]] | None:
    """Find the largest size to a hundredth of a pixel, as the canvas does."""
    low = max(MIN_FONT_SIZE, slot.font_size_min) * 100
    high = slot.font_size_max * 100
    best = None
    while low <= high:
        middle = (low + high) // 2
        size = middle / 100
        measure = style.measure(size, metrics)
        lines = wrap(text, box.w, measure)
        if fits(lines, box, measure, slot.max_lines, size * (line_height or slot.line_height)):
            best = size, lines
            low = middle + 1
        else:
            high = middle - 1
    return best


def chip_box(
    box: Bbox, slot: TextSlot, lines: list[str], width: Callable[[str], float], line_height: float
) -> Bbox:
    measured_width = max(1, ceil(max(map(width, lines))))
    height = len(lines) * line_height
    spare_w, spare_h = box.w - measured_width, box.h - height
    left = floor(box.x + {"left": 0, "center": spare_w / 2, "right": spare_w}[slot.align])
    text_top = box.y + {"top": 0, "middle": spare_h / 2, "bottom": spare_h}[slot.valign]
    top = floor(text_top)
    return Bbox.model_construct(
        x=left - CHIP_X,
        y=top - CHIP_Y,
        w=measured_width + 2 * CHIP_X + int(slot.align == "center"),
        h=ceil(text_top + height) - top + 2 * CHIP_Y,
    )
