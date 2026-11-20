"""Doc 12 V3: measure palette and local detail on a common poster-sized sample."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from math import ceil, dist, floor
from typing import cast

from PIL import Image, ImageFilter

SAMPLE_SIZE = (108, 135)
BAKED_TEXT_MIN_CHARS = 3
CALM_BUSYNESS_MAX = 0.08

type Region = tuple[str, Mapping[str, float]]
type RGB = tuple[int, int, int]


@dataclass(frozen=True)
class CodeSignals:
    ocr_chars_found: int
    palette_distance: float
    region_busyness: tuple[tuple[str, float], ...]

    @property
    def max_busyness(self) -> float:
        return max((density for _, density in self.region_busyness), default=0.0)


class SignalError(ValueError):
    """The stored image is not a decodable PNG."""


def decode(png: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(png), formats=("PNG",)) as img:
            return img.convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise SignalError("Invalid PNG image") from exc


def _linear(channel: int) -> float:
    v = channel / 255
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _lab_axis(t: float) -> float:
    delta = 6 / 29
    return t ** (1 / 3) if t > delta**3 else t / (3 * delta**2) + 4 / 29


def rgb_to_lab(rgb: RGB) -> tuple[float, float, float]:
    """sRGB8 to CIELAB, using the D65 reference white."""
    r, g, b = map(_linear, rgb)
    x = _lab_axis((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047)
    y = _lab_axis(0.2126729 * r + 0.7151522 * g + 0.0721750 * b)
    z = _lab_axis((0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883)
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)


def _sample(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img if img.size == SAMPLE_SIZE else img.resize(SAMPLE_SIZE, Image.Resampling.BICUBIC)


def palette_distance(img: Image.Image, palette_hexes: Sequence[str]) -> float:
    if not palette_hexes:
        return 0.0
    targets = []
    for colour in palette_hexes:
        r, g, b = bytes.fromhex(colour.removeprefix("#"))
        targets.append(rgb_to_lab((r, g, b)))
    sample = _sample(img)
    count = sample.width * sample.height
    # At most one distinct RGB triple per pixel. Weight repeats instead of converting again.
    colours = sample.getcolors(maxcolors=count)
    assert colours is not None
    total = 0.0
    for frequency, pixel in colours:
        lab = rgb_to_lab(cast(RGB, pixel))  # _sample guarantees RGB mode.
        total += frequency * min(dist(lab, target) for target in targets)
    return round(total / count, 2)


def _edges(img: Image.Image) -> Image.Image:
    return img.convert("L").filter(ImageFilter.FIND_EDGES)


def _density(edges: Image.Image, box: Mapping[str, float]) -> float:
    w, h = edges.size
    # Filter before cropping. Pillow copies (does not filter) the outermost pixel ring.
    left, top = max(1, floor(box["x"] * w)), max(1, floor(box["y"] * h))
    right = min(w - 1, ceil((box["x"] + box["w"]) * w))
    bottom = min(h - 1, ceil((box["y"] + box["h"]) * h))
    if box["w"] <= 0 or box["h"] <= 0 or right <= left or bottom <= top:
        return 0.0
    histogram = edges.crop((left, top, right, bottom)).histogram()
    return sum(histogram[33:]) / sum(histogram)


def edge_density(img: Image.Image, box: Mapping[str, float]) -> float:
    return _density(_edges(_sample(img)), box)


def compute_signals(
    png: bytes, *, palette_hexes: Sequence[str], regions: Sequence[Region], ocr_text: str
) -> CodeSignals:
    sample = _sample(decode(png))
    edges = _edges(sample)
    return CodeSignals(
        sum(not char.isspace() for char in ocr_text),
        palette_distance(sample, palette_hexes),
        tuple((label, _density(edges, box)) for label, box in regions),
    )
