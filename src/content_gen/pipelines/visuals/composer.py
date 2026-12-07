"""Compose an editable poster from approved copy and brand-scoped inputs (#75)."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from math import floor
from typing import Literal, TypedDict

from content_gen.agents.v0_checks import _lines
from content_gen.contracts.generated.internal.poster_template_schema import (
    Bbox,
    PosterTemplate,
    TextSlot,
)
from content_gen.pipelines.visuals.templates import CHAR_WIDTH_EM
from content_gen.prompts.blocks.core import mapping, records, sequence

from .design import font_weights, validate_design


@dataclass(frozen=True)
class GeneratedBackground:
    asset_id: str
    model: str
    seed: int
    prompt_ref: str


@dataclass(frozen=True)
class PhotoBackground:
    asset_id: str


@dataclass(frozen=True)
class SolidBackground:
    colour_role: str = "background"


@dataclass(frozen=True)
class CutoutLayer:
    asset_id: str
    mask_asset_id: str
    alt: str
    model: str
    seed: int | None
    prompt_ref: str


BackgroundChoice = GeneratedBackground | PhotoBackground | SolidBackground


@dataclass(frozen=True)
class ComposeInput:
    post_id: str
    version: int
    template: PosterTemplate
    poster_copy: Mapping[str, object]
    art_direction: Mapping[str, object]
    assets: Mapping[str, object]
    background: BackgroundChoice
    language: str
    cutout: CutoutLayer | None = None


@dataclass(frozen=True)
class ComposeResult:
    document: dict[str, object]
    warnings: tuple[str, ...]


class ComposeError(ValueError):
    """The named input cannot produce a design."""


_Colours = list[tuple[str, str]]  # (role, hex) in brand order, including repeated roles
_Role = Literal[
    "background", "cutout", "photo", "graphic", "scrim", "headline", "subhead", "cta", "tag", "logo"
]
_ChangedBy = Literal["ai", "system"]
_HEX = re.compile(r"#[0-9a-fA-F]{6}")


class _Provenance(TypedDict):
    node: str
    model: str
    seed: int | None
    prompt: str | None
    bundle_version: int


class _Layer(TypedDict):
    id: str
    type: Literal["image", "shape", "text"]
    role: _Role
    bbox: dict[str, int]
    props: dict[str, object]
    last_changed_by: _ChangedBy
    provenance: _Provenance


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ComposeError(f"{field} requires a nonempty string.")
    return value


def _hex(value: object, field: str) -> str:
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ComposeError(f"{field} requires a six-digit hex colour.")
    return value


def _linear(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


_LINEAR_SRGB = tuple(_linear(channel / 255) for channel in range(256))


def rgb_luminance(red: int, green: int, blue: int) -> float:
    return 0.2126 * _LINEAR_SRGB[red] + 0.7152 * _LINEAR_SRGB[green] + 0.0722 * _LINEAR_SRGB[blue]


def colour_luminance(colour: str) -> float:
    red, green, blue = bytes.fromhex(_hex(colour, "colour")[1:])
    return rgb_luminance(red, green, blue)


def contrast_ratio(hex_a: str, hex_b: str) -> float:
    """WCAG 2.x contrast for two opaque sRGB colours."""
    a, b = sorted((colour_luminance(hex_a), colour_luminance(hex_b)))
    return (b + 0.05) / (a + 0.05)


def _brand_colours(fields: Mapping[str, object]) -> _Colours:
    colours = [
        (_text(item.get("role"), "s6.colours role"), _hex(value, "s6.colours hex"))
        for item in records(fields.get("s6.colours"))
        if (value := item.get("hex")) is not None
    ]
    if not colours:
        raise ComposeError("s6.colours has no usable brand colours.")
    return colours


def _brand_fill(colours: _Colours, role: str) -> str:
    for wanted_role in (role, "background"):
        for token_role, colour in colours:
            if token_role == wanted_role:
                return colour
    return colours[0][1]


def _text_colour(colours: _Colours, fill: str, role: str, warnings: list[str]) -> str:
    def ratio(colour: str) -> float:
        return contrast_ratio(colour, fill)

    best = max((colour for key, colour in colours if key != "accent"), key=ratio, default=None)
    if best is not None and ratio(best) >= 4.5:
        return best
    warnings.append(f"{role} uses black/white for contrast.")
    return max(("#000000", "#FFFFFF"), key=ratio)


def _font_props(fonts: list[Mapping[str, object]], role: str) -> dict[str, object]:
    font = next((item for item in fonts if item.get("role") == role), fonts[0])
    family = _text(font.get("family"), "s6.fonts family")
    raw_weights = font_weights(font)
    weights = [weight for weight in raw_weights if type(weight) is int]
    if not weights or len(weights) != len(raw_weights):
        raise ComposeError(f"s6.fonts weights must be a nonempty integer list for {family}.")
    props: dict[str, object] = {
        "font_family": family,
        "font_weight": max(weights) if role == "headline" else min(weights),
    }
    if (asset_id := font.get("asset_id")) is not None:
        props["font_asset_id"] = _text(asset_id, "s6.fonts asset_id")
    return props


def _font_size(text: str, slot: TextSlot, warnings: list[str]) -> int:
    def fits(size: int) -> bool:
        width = floor(slot.bbox.w / (CHAR_WIDTH_EM * size))
        if width < 1:
            return False
        lines = _lines(text, width)
        return lines <= slot.max_lines and lines * size * slot.line_height <= slot.bbox.h

    largest = slot.font_size_max - slot.font_size_max % 2
    for size in range(largest, slot.font_size_min - 1, -2):
        if fits(size):
            return size
    if not fits(slot.font_size_min):
        warnings.append(f"{slot.role} text may overflow its slot.")
    return slot.font_size_min


def _chosen_assets(inp: ComposeInput, snapshot: Mapping[str, object]) -> tuple[str, str | None]:
    candidates = mapping(snapshot.get("retrieval_candidates"))
    logo = _text(inp.assets.get("logo_choice"), "V2 logo_choice")
    if not any(logo == item.get("asset_id") for item in records(candidates.get("logos"))):
        raise ComposeError(f"V2 logo {logo!r} is not a logo candidate in the snapshot.")
    hero = next(
        (
            _text(item.get("id"), "V2 hero id")
            for item in records(inp.assets.get("ranked"))
            if item.get("use") == "hero"
        ),
        None,
    )
    photos = [item.get("asset_id") for item in records(candidates.get("photos"))]
    if hero is not None and hero not in photos:
        raise ComposeError(f"V2 hero {hero!r} is not a photo candidate in the snapshot.")
    if isinstance(inp.background, PhotoBackground) and inp.background.asset_id not in photos:
        raise ComposeError(f"Background photo {inp.background.asset_id!r} is not in the snapshot.")
    return logo, hero


def _layer(
    kind: Literal["image", "shape", "text"],
    role: _Role,
    box: Bbox,
    props: dict[str, object],
    changed_by: _ChangedBy,
    provenance: _Provenance,
) -> _Layer:
    return {
        "id": "layer_panel" if role == "graphic" else f"layer_{role}",
        "type": kind,
        "role": role,
        "bbox": {"x": box.x, "y": box.y, "w": box.w, "h": box.h},
        "props": props,
        "last_changed_by": changed_by,
        "provenance": provenance.copy(),
    }


def _image(
    role: Literal["background", "photo", "logo"],
    box: Bbox,
    asset_id: str,
    fit: Literal["cover", "contain"],
    provenance: _Provenance,
    *,
    changed_by: _ChangedBy = "ai",
) -> _Layer:
    return _layer(
        "image", role, box, {"asset_id": asset_id, "fit": fit, "opacity": 1}, changed_by, provenance
    )


def _contains(outer: Bbox, inner: Bbox) -> bool:
    return (
        outer.x <= inner.x
        and outer.y <= inner.y
        and outer.x + outer.w >= inner.x + inner.w
        and outer.y + outer.h >= inner.y + inner.h
    )


def _padded_text_box(slots: list[tuple[TextSlot, str]], canvas: Bbox) -> Bbox:
    if not slots:
        raise ComposeError("An unbounded V1 scrim needs at least one text slot.")
    left = max(0, min(slot.bbox.x for slot, _ in slots) - 24)
    top = max(0, min(slot.bbox.y for slot, _ in slots) - 24)
    right = min(canvas.w, max(slot.bbox.x + slot.bbox.w for slot, _ in slots) + 24)
    bottom = min(canvas.h, max(slot.bbox.y + slot.bbox.h for slot, _ in slots) + 24)
    return Bbox(x=left, y=top, w=right - left, h=bottom - top)


def _palette_fill(art: Mapping[str, object]) -> str:
    palette = sequence(mapping(art.get("background")).get("palette"))
    return _hex(palette[0] if palette else None, "V1 background palette[0]")


def compose(inp: ComposeInput, snapshot: Mapping[str, object]) -> ComposeResult:
    """Layer the selected assets and verbatim V0 copy without changing the inputs."""
    template = inp.template
    art = inp.art_direction
    if inp.language != "en":
        raise ComposeError("Composer only supports language 'en'.")
    if art.get("template_id") != template.template_id:
        raise ComposeError(f"V1 template_id must match {template.template_id}.")
    if inp.version < 1:
        raise ComposeError("Design version must be at least 1.")
    logo, hero = _chosen_assets(inp, snapshot)
    brand_id = _text(snapshot.get("brand_id"), "Snapshot brand_id")
    bundle_version = snapshot.get("package_version")
    if type(bundle_version) is not int or bundle_version < 1:
        raise ComposeError("Snapshot package_version must be a positive integer.")
    fields = mapping(snapshot.get("fields"))
    colours = _brand_colours(fields)
    fonts = records(fields.get("s6.fonts"))
    if not fonts:
        raise ComposeError("s6.fonts has no brand fonts.")

    warnings: list[str] = []
    provenance: _Provenance = {
        "node": "compose",
        "model": "deterministic",
        "seed": None,
        "prompt": None,
        "bundle_version": bundle_version,
    }
    canvas = Bbox(x=0, y=0, w=template.canvas.w, h=template.canvas.h)
    choice = inp.background
    base_fill = None
    if isinstance(choice, SolidBackground):
        base_fill = _brand_fill(colours, choice.colour_role)
        background = _layer(
            "shape", "background", canvas, {"fill": base_fill, "opacity": 1}, "system", provenance
        )
    else:
        image_provenance = provenance
        if isinstance(choice, GeneratedBackground):
            image_provenance = {
                "node": "image",
                "model": choice.model,
                "seed": choice.seed,
                "prompt": choice.prompt_ref,
                "bundle_version": bundle_version,
            }
        background = _image("background", canvas, choice.asset_id, "cover", image_provenance)
    layers = [background]
    if inp.cutout is not None and (cutout_slot := template.cutout_slot) is not None:
        cutout = inp.cutout
        layers.append(
            _layer(
                "image",
                "cutout",
                cutout_slot.bbox,
                {
                    "asset_id": cutout.asset_id,
                    "mask_asset_id": cutout.mask_asset_id,
                    "fit": cutout_slot.fit,
                    "opacity": 1,
                    "alt": cutout.alt,
                },
                "ai",
                {
                    "node": "image_matte" if cutout.seed is not None else "compose",
                    "model": cutout.model,
                    "seed": cutout.seed,
                    "prompt": cutout.prompt_ref,
                    "bundle_version": bundle_version,
                },
            )
        )

    if (photo := template.photo_slot) is not None:
        if hero is None:
            warnings.append("No approved photo for the photo slot; the background fills it.")
        elif not (isinstance(choice, PhotoBackground) and choice.asset_id == hero):
            layers.append(_image("photo", photo.bbox, hero, photo.fit, provenance))

    slots = mapping(inp.poster_copy.get("slots"))
    texts = [
        (slot, _text(mapping(value).get("text"), f"V0 {slot.role} text"))
        for slot in template.text_slots
        if (value := slots.get(slot.role)) is not None
    ]
    surfaces: list[tuple[Bbox, str]] = []  # panel takes priority over scrim for text contrast
    panel_layer = None
    if (panel := template.panel) is not None:
        fill = _brand_fill(colours, panel.colour_role)
        surfaces.append((panel.bbox, fill))
        panel_layer = _layer(
            "shape", "graphic", panel.bbox, {"fill": fill, "opacity": 1}, "system", provenance
        )
        if inp.cutout is None:
            layers.append(panel_layer)
    scrim = mapping(art.get("scrim"))
    needed = scrim.get("needed")
    if not isinstance(needed, bool):
        raise ComposeError("V1 scrim.needed must be a boolean.")
    if needed:
        template_box = template.scrim.bbox if template.scrim is not None else None
        box = template_box or _padded_text_box(texts, canvas)
        fill = _hex(scrim.get("colour"), "V1 scrim.colour")
        opacity = scrim.get("opacity")
        if (
            isinstance(opacity, bool)
            or not isinstance(opacity, int | float)
            or not 0 <= opacity <= 1
        ):
            raise ComposeError("V1 scrim.opacity must be a number from 0 to 1.")
        surfaces.append((box, fill))
        layers.append(
            _layer("shape", "scrim", box, {"fill": fill, "opacity": opacity}, "ai", provenance)
        )

    if inp.cutout is not None and panel_layer is not None:
        layers.append(panel_layer)

    for slot, text in texts:
        under_slot = next((fill for box, fill in surfaces if _contains(box, slot.bbox)), base_fill)
        if under_slot is None:
            base_fill = under_slot = _palette_fill(art)
        props = _font_props(fonts, slot.font_role)
        props.update(
            text=text,
            font_size=_font_size(text, slot, warnings),
            colour=_text_colour(colours, under_slot, slot.role, warnings),
            align=slot.align,
            line_height=slot.line_height,
            opacity=1,
        )
        layers.append(_layer("text", slot.role, slot.bbox, props, "ai", provenance))
    layers.append(
        _image("logo", template.logo_zone.bbox, logo, "contain", provenance, changed_by="system")
    )
    if len({layer["id"] for layer in layers}) != len(layers):
        raise ComposeError(f"Template {template.template_id} produces duplicate layer ids.")

    document: dict[str, object] = {
        "schema_version": 2,
        "post_id": inp.post_id,
        "version": inp.version,
        "language": inp.language,
        "canvas": {
            "w": canvas.w,
            "h": canvas.h,
            "format": template.canvas.format,
            "template": template.template_id,
        },
        "tokens_ref": f"pkg_{brand_id}_v{bundle_version}",
        "layers": layers,
    }
    validate_design(document)
    return ComposeResult(document, tuple(warnings))
