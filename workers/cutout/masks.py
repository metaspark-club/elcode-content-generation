"""Prepare oriented RGB photos and renderer-compatible PNG masks."""

from collections.abc import Callable
from io import BytesIO
from math import ceil, floor

from PIL import Image, ImageChops, ImageFilter, ImageOps

from content_gen.ports.image import SubjectBox

type Segmenter = Callable[[Image.Image], Image.Image]

MAX_SOURCE_EDGE = 4096
MAX_SOURCE_PIXELS = 48_000_000


class MaskError(ValueError):
    """A safe explanation of invalid image or mask input."""


def open_source(data: bytes) -> Image.Image:
    with Image.open(BytesIO(data)) as image:
        if image.width * image.height > MAX_SOURCE_PIXELS:
            raise MaskError("Source photo exceeds the pixel limit")
        oriented = ImageOps.exif_transpose(image)
        source = oriented.convert("RGBA" if oriented.has_transparency_data else "RGB")
    source.thumbnail((MAX_SOURCE_EDGE, MAX_SOURCE_EDGE), Image.Resampling.LANCZOS)
    return source


def _validate_mask(mask: Image.Image) -> None:
    foreground = sum(mask.histogram()[128:])
    if not foreground or foreground * 1000 >= mask.width * mask.height * 995:
        raise MaskError("Subject mask is empty or nearly full")


def coarse_mask(source: Image.Image, box: SubjectBox, segment: Segmenter) -> Image.Image:
    width, height = source.size
    bounds = (
        floor(box.x * width),
        floor(box.y * height),
        ceil((box.x + box.w) * width),
        ceil((box.y + box.h) * height),
    )
    region = source.crop(bounds).convert("RGB")
    prediction = segment(region)
    if prediction.mode != "L":
        raise MaskError("Expected a grayscale segmentation mask")
    _validate_mask(prediction)
    mask = Image.new("L", source.size)
    mask.paste(prediction.resize(region.size, Image.Resampling.BILINEAR), bounds[:2])
    _validate_mask(mask)
    return mask


_EDGE_WEIGHTS = tuple(min(255, value * 4) for value in range(256))
_TRANSITION = tuple(255 if 12 < value < 243 else 0 for value in range(256))
_ALPHA_LEVELS = tuple(min(255, max(0, round((value - 12) * 255 / 231))) for value in range(256))


def alpha_mask(source: Image.Image, data: bytes) -> Image.Image:
    with Image.open(BytesIO(data)) as coarse:
        if coarse.format != "PNG" or coarse.mode != "L" or coarse.size != source.size:
            raise MaskError("Coarse mask must be a grayscale PNG matching the source size")
        _validate_mask(coarse)
        # Smooth uncertain alpha in flat regions while preserving edges in the source.
        edges = source.convert("L").filter(ImageFilter.FIND_EDGES).point(_EDGE_WEIGHTS)
        smooth = coarse.filter(ImageFilter.GaussianBlur(1))
        refined = Image.composite(coarse, smooth, edges)
        alpha = Image.composite(refined, coarse, coarse.point(_TRANSITION)).point(_ALPHA_LEVELS)
    if source.mode == "RGBA":
        alpha = ImageChops.multiply(alpha, source.getchannel("A"))
    _validate_mask(alpha)
    mask = Image.new("LA", source.size, (255, 255))
    mask.putalpha(alpha)
    return mask
