"""Compose an editable poster from approved copy and brand-scoped inputs (#75)."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict, cast

from content_gen.contracts.generated.internal.poster_template_schema import (
    Bbox,
    PosterTemplate,
)
from content_gen.ports.font_metrics import FontMetricsPort
from content_gen.prompts.blocks.core import mapping, records, sequence

from .design import font_weights, validate_design
from .template_contrast import BLACK_WHITE, contrast_ratio, text_treatment
from .text_layout import MIN_FONT_SIZE, TextStyle, chip_box, fit_text, text_box, wrap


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
    "background",
    "cutout",
    "photo",
    "decoration",
    "scrim",
    "headline",
    "subhead",
    "cta",
    "tag",
    "logo",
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
    name: NotRequired[str]


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ComposeError(f"{field} requires a nonempty string.")
    return value


def _hex(value: object, field: str) -> str:
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ComposeError(f"{field} requires a six-digit hex colour.")
    return value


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


def layout_palette(fields: Mapping[str, object]) -> dict[str, str]:
    # The first token for each role is the one used in the canvas layout palette.
    palette: dict[str, str] = {}
    for role, colour in _brand_colours(fields):
        palette.setdefault(role, colour)
    return palette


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
        "id": f"layer_{role}",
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


def decoration_paint(
    template: PosterTemplate,
    palette: Mapping[str, str],
    background: str,
) -> list[tuple[str, Bbox, dict[str, object]]]:
    paint = []
    for index, decoration in enumerate(template.decorations or [], 1):
        props: dict[str, object] = {
            "kind": "rect" if decoration.points is None else "polygon",
            "fill": palette.get(decoration.colour_role, palette.get("background", background)),
            "opacity": 1 if decoration.opacity is None else decoration.opacity,
        }
        if decoration.points is not None:
            props["points"] = [point.model_dump() for point in decoration.points]
        paint.append((f"layer_layout_decoration_{index}", decoration.bbox, props))
    return paint


def _decoration(
    identifier: str, name: str, box: Bbox, props: dict[str, object], provenance: _Provenance
) -> _Layer:
    return {
        **_layer("shape", "decoration", box, props, "system", provenance),
        "id": identifier,
        "name": name,
    }


def overlay_paint(
    template: PosterTemplate,
    palette: Mapping[str, str],
    background: str,
) -> tuple[Bbox, dict[str, object]] | None:
    overlay = template.panel or (template.scrim if template.scrim.mode != "none" else None)
    if overlay is None or overlay.bbox is None:
        return None
    fill = palette.get(overlay.colour_role, background)
    props: dict[str, object] = {
        "kind": "rect",
        "fill": fill,
        "opacity": 1 if template.panel else template.scrim.opacity,
    }
    if template.panel is None and template.scrim.mode == "gradient":
        props["gradient"] = {
            "angle": 90,
            "stops": [
                {"offset": 0, "colour": fill, "opacity": 1},
                {"offset": 1, "colour": fill, "opacity": 0},
            ],
        }
    return overlay.bbox, props


def _palette_fill(art: Mapping[str, object]) -> str:
    palette = sequence(mapping(art.get("background")).get("palette"))
    return _hex(palette[0] if palette else None, "V1 background palette[0]")


def compose(
    inp: ComposeInput, snapshot: Mapping[str, object], *, metrics: FontMetricsPort | None = None
) -> ComposeResult:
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
    palette = layout_palette(fields)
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
    default_background = "#FFFFFF"
    photo = template.photo_slot
    place_background_photo = photo is not None and (
        hero is None or (isinstance(choice, PhotoBackground) and choice.asset_id == hero)
    )
    if isinstance(choice, SolidBackground):
        default_background = _brand_fill(colours, choice.colour_role)
        background = _layer(
            "shape",
            "background",
            canvas,
            {"kind": "rect", "fill": default_background, "opacity": 1},
            "system",
            provenance,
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
        background = _image(
            "background",
            photo.bbox if photo and place_background_photo else canvas,
            choice.asset_id,
            photo.fit if photo and place_background_photo else "cover",
            image_provenance,
        )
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

    if photo is not None:
        if hero is None and isinstance(choice, SolidBackground):
            warnings.append("No approved photo for the photo slot; the background fills it.")
        elif hero is not None and not place_background_photo:
            layers.append(_image("photo", photo.bbox, hero, photo.fit, provenance))

    if overlay := overlay_paint(template, palette, default_background):
        box, props = overlay
        layer = _layer("shape", "scrim", box, props, "system", provenance)
        layer["id"] = "layer_layout_scrim"
        layer["name"] = "Layout panel" if template.panel else "Layout scrim"
        layers.append(layer)
    for identifier, box, props in decoration_paint(template, palette, default_background):
        layers.append(_decoration(identifier, "Layout decoration", box, props, provenance))

    slots = mapping(inp.poster_copy.get("slots"))
    for slot in template.text_slots:
        if (value := slots.get(slot.role)) is None:
            continue
        text = _text(mapping(value).get("text"), f"V0 {slot.role} text")
        backing = None
        if slot.colour_role or slot.backing_colour_role:
            colour, backing = text_treatment(slot, layers, palette, default_background)
            if colour in BLACK_WHITE and colour not in palette.values():
                warnings.append(f"{slot.role} uses black/white for contrast.")
        else:
            surface = (
                str(overlay[1]["fill"])
                if template.panel and overlay
                else default_background
                if isinstance(choice, SolidBackground)
                else _palette_fill(art)
            )
            colour = _text_colour(colours, surface, slot.role, warnings)

        props = _font_props(fonts, slot.font_role)
        style = TextStyle(
            slot.weight or cast(int, props["font_weight"]),
            slot.case or "none",
            slot.letter_spacing or 0,
            str(props["font_family"]),
            cast(str | None, props.get("font_asset_id")),
            bool(slot.italic),
        )
        box = text_box(slot.bbox, backed=backing is not None)
        fitted = fit_text(text, slot, box, style, metrics)
        if fitted is None:
            if backing is not None:
                raise ComposeError(
                    f"{slot.role} text cannot fit its backing at the template minimum."
                )
            warnings.append(f"{slot.role} text may overflow its slot.")
            size = float(max(MIN_FONT_SIZE, slot.font_size_min))
            lines = wrap(text, box.w, style.measure(size, metrics))
        else:
            size, lines = fitted
        props.update(
            text=text,
            font_size=size,
            font_weight=style.weight,
            colour=colour,
            align=slot.align,
            line_height=slot.line_height,
            valign=slot.valign,
            autofit=True,
            opacity=1,
        )
        for name, setting in (
            ("italic", slot.italic),
            ("text_case", slot.case),
            ("letter_spacing", slot.letter_spacing),
        ):
            if setting is not None:
                props[name] = setting
        if backing is not None:
            chip = chip_box(box, slot, lines, style.measure(size, metrics), size * slot.line_height)
            identifier = f"layer_layout_backing_{slot.role}"
            name = "Tag chip" if slot.role == "tag" else "Text backing"
            layers.append(
                _decoration(
                    identifier,
                    name,
                    chip,
                    {"kind": "rect", "fill": backing, "opacity": 1},
                    provenance,
                )
            )
            accent = palette.get(slot.backing_colour_role or "")
            if accent and accent != backing:
                layers.append(
                    _decoration(
                        f"{identifier}_accent",
                        "Tag accent",
                        chip.model_copy(update={"w": 6}),
                        {"kind": "rect", "fill": accent, "opacity": 1},
                        provenance,
                    )
                )
        layers.append(_layer("text", slot.role, box, props, "ai", provenance))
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
