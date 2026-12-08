"""Conservative contrast over the same ordered template shapes as the canvas."""

from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple, cast

from content_gen.contracts.generated.internal.poster_template_schema import Bbox, TextSlot
from content_gen.prompts.blocks.core import mapping, records

from .design import design_box

AA = 4.5
BLACK_WHITE = ("#000000", "#FFFFFF")
type Rgb = tuple[float, float, float]
type Point = tuple[float, float]
_EPSILON = 1e-6


def _linear(channel: float) -> float:
    channel /= 255
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


_LINEAR_SRGB = tuple(_linear(channel) for channel in range(256))


def rgb_luminance(red: int, green: int, blue: int) -> float:
    return 0.2126 * _LINEAR_SRGB[red] + 0.7152 * _LINEAR_SRGB[green] + 0.0722 * _LINEAR_SRGB[blue]


def _channels(colour: str) -> Rgb:
    red, green, blue = bytes.fromhex(colour[1:])
    return red, green, blue


def luminance(rgb: Rgb) -> float:
    red, green, blue = rgb
    return 0.2126 * _linear(red) + 0.7152 * _linear(green) + 0.0722 * _linear(blue)


def colour_luminance(colour: str) -> float:
    return luminance(_channels(colour))


def contrast_ratio(first: str, second: str) -> float:
    a, b = sorted((colour_luminance(first), colour_luminance(second)))
    return (b + 0.05) / (a + 0.05)


def _corners(box: Bbox) -> tuple[Point, ...]:
    x, y, right, bottom = box.x, box.y, box.x + box.w, box.y + box.h
    return (x, y), (right, y), (right, bottom), (x, bottom)


def _side(a: Point, b: Point, point: Point) -> float:
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def _polygon_edges(points: Sequence[Point]) -> list[tuple[Point, Point, int]] | None:
    edges = []
    if len(set(points)) != len(points):
        return None
    for start, end in zip(points, (*points[1:], points[0]), strict=True):
        sides = [_side(start, end, point) for point in points]
        positive = any(side > _EPSILON for side in sides)
        negative = any(side < -_EPSILON for side in sides)
        if positive and negative:
            return None
        if positive or negative:
            edges.append((start, end, 1 if positive else -1))
    return edges or None


def convex_polygon(points: Sequence[Point]) -> bool:
    return _polygon_edges(points) is not None


def _coverage(
    layer: Mapping[str, object], target: Bbox
) -> Literal["none", "full", "partial", "unknown"]:
    box = design_box(layer["bbox"])
    if layer.get("rotation") or layer.get("shadow"):
        return "unknown"
    if (
        box.x >= target.x + target.w
        or target.x >= box.x + box.w
        or box.y >= target.y + target.h
        or target.y >= box.y + box.h
    ):
        return "none"
    props = mapping(layer["props"])
    if layer["type"] != "shape" or props.get("gradient") or props.get("stroke"):
        return "unknown"
    kind = props.get("kind", "rect")
    if kind == "rect" and not props.get("radius"):
        return (
            "full"
            if all(
                box.x <= x <= box.x + box.w and box.y <= y <= box.y + box.h
                for x, y in _corners(target)
            )
            else "partial"
        )
    if kind != "polygon":
        return "unknown"

    points = [
        (box.x + cast(float, point["x"]) * box.w, box.y + cast(float, point["y"]) * box.h)
        for point in records(props["points"])
    ]
    edges = _polygon_edges(points)
    if edges is None:
        return "unknown"
    full = True
    for start, end, direction in edges:
        distances = [direction * _side(start, end, corner) for corner in _corners(target)]
        if max(distances) <= 0:
            return "none"
        full &= min(distances) >= 0
    return "full" if full else "partial"


def backdrop_colours(target: Bbox, behind: Sequence[Mapping[str, object]]) -> set[Rgb | None]:
    colours: set[Rgb | None] = {None}
    for layer in behind:
        props = mapping(layer["props"])
        opacity = cast(float, props["opacity"])
        if layer.get("hidden") or not opacity:
            continue
        area = _coverage(layer, target)
        if area == "none":
            continue
        if area == "unknown":
            colours.add(None)
            continue
        fill = _channels(str(props["fill"]))
        mixed: set[Rgb | None] = (
            {fill}
            if opacity == 1
            else {
                None
                if colour is None
                else (
                    fill[0] * opacity + colour[0] * (1 - opacity),
                    fill[1] * opacity + colour[1] * (1 - opacity),
                    fill[2] * opacity + colour[2] * (1 - opacity),
                )
                for colour in colours
            }
        )
        colours = mixed if area == "full" else colours | mixed
        if len(colours) > 64:
            colours = {None}
    return colours


class Treatment(NamedTuple):
    colour: str
    backing: str | None = None


def _pick(candidates: Sequence[str], backdrops: set[Rgb | None]) -> str | None:
    if None in backdrops:
        return None
    tones = [luminance(colour) for colour in backdrops if colour is not None]
    for colour in candidates:
        tone = colour_luminance(colour)
        if all((max(tone, base) + 0.05) / (min(tone, base) + 0.05) >= AA for base in tones):
            return colour
    return None


def text_treatment(
    slot: TextSlot,
    behind: Sequence[Mapping[str, object]],
    palette: Mapping[str, str],
    default_background: str,
) -> Treatment:
    preferred = palette.get("text", next(iter(palette.values()), "#000000"))
    background = palette.get("background", default_background)
    candidates = list(
        dict.fromkeys(
            colour
            for colour in (
                palette.get(slot.colour_role or "text", preferred),
                preferred,
                background,
                palette.get("neutral"),
                palette.get("accent"),
            )
            if colour
        )
    )
    if slot.backing_colour_role is None:
        tones = backdrop_colours(slot.bbox, behind)
        if colour := _pick(candidates, tones) or _pick(BLACK_WHITE, tones):
            return Treatment(colour)

    backings = dict.fromkeys((palette.get(slot.backing_colour_role or ""), background, *candidates))
    for backing in backings:
        if backing and (colour := _pick(candidates, {_channels(backing)})):
            return Treatment(colour, backing)
    # Sparse or low-contrast palettes still produce legible text on the selected backing.
    backing = next(colour for colour in backings if colour)
    return Treatment(max(BLACK_WHITE, key=lambda colour: contrast_ratio(colour, backing)), backing)
