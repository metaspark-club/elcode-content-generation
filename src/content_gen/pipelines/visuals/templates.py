"""Brand-agnostic poster catalogue and load-time geometry guards (#69)."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from math import ceil, floor
from pathlib import Path
from types import MappingProxyType
from typing import Annotated

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from content_gen.contracts.generated.internal.poster_template_schema import Bbox, PosterTemplate
from content_gen.contracts.shared import SHARED_CONTRACTS

from .template_contrast import convex_polygon
from .text_layout import CHAR_WIDTH_EM as CHAR_WIDTH_EM
from .text_layout import MIN_FONT_SIZE, copy_geometry, slot_style

CATALOGUE_DIR: Path = SHARED_CONTRACTS / "templates"
_SCHEMA_PATH = (
    Path(__file__).resolve().parents[4] / "contracts/schemas/internal/poster_template.schema.json"
)


class TemplateError(ValueError):
    """One or more catalogue violations, each prefixed with its template ID."""


# #69 specifies this public exception name for catalogue lookups.
class TemplateNotFound(KeyError):  # noqa: N818
    """The requested ID is not in the loaded catalogue."""


@dataclass(frozen=True)
class TemplateCatalogue:
    version: str
    templates: Mapping[str, PosterTemplate]

    def get(self, template_id: str) -> PosterTemplate:
        try:
            return self.templates[template_id]
        except KeyError:
            raise TemplateNotFound(template_id) from None


class _CatalogueIndex(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    catalogue_version: str = Field(min_length=1)
    templates: list[Annotated[str, Field(pattern=r"^template_[a-z0-9_]+_v[0-9]+$")]] = Field(
        min_length=1
    )


def _inside(inner: Bbox, outer: Bbox) -> bool:
    return (
        inner.x >= outer.x
        and inner.y >= outer.y
        and inner.x + inner.w <= outer.x + outer.w
        and inner.y + inner.h <= outer.y + outer.h
    )


def boxes_intersect(a: Bbox, b: Bbox) -> bool:
    return a.x < b.x + b.w and b.x < a.x + a.w and a.y < b.y + b.h and b.y < a.y + a.h


def supports_background_mode(template: PosterTemplate, mode: str) -> bool:
    # The catalogue omits the standard solid option. Cut-out templates require
    # an explicitly supported mode when selected for a new draft.
    return mode in template.background_modes or (mode == "solid" and template.cutout_slot is None)


def check_template(t: PosterTemplate) -> list[str]:
    """Return every geometry violation; touching edges are not intersections."""
    problems: list[str] = []

    def report(rule: str, detail: str) -> None:
        problems.append(f"{t.template_id}: {rule}: {detail}")

    canvas = Bbox(x=0, y=0, w=1080, h=1350)
    margins = Bbox(
        x=t.margins.left,
        y=t.margins.top,
        w=1080 - t.margins.left - t.margins.right,
        h=1350 - t.margins.top - t.margins.bottom,
    )
    text_rects = [
        (f"text_slots[{i}] ({slot.role})", slot.bbox) for i, slot in enumerate(t.text_slots)
    ]
    logo = t.logo_zone.bbox
    rects = [*text_rects, ("logo_zone", logo)]
    rects.extend((f"text_safe_zones[{i}]", rect) for i, rect in enumerate(t.text_safe_zones))
    if t.photo_slot is not None:
        rects.append(("photo_slot", t.photo_slot.bbox))
    if t.cutout_slot is not None:
        rects.append(("cutout_slot", t.cutout_slot.bbox))
        for name, rect in [*text_rects, ("logo_zone", logo)]:
            if boxes_intersect(t.cutout_slot.bbox, rect):
                report("cutout", f"cutout_slot intersects {name}")
    if t.panel is not None:
        rects.append(("panel", t.panel.bbox))
    if t.scrim.bbox is not None:
        rects.append(("scrim", t.scrim.bbox))
    for i, decoration in enumerate(t.decorations or []):
        name = f"decorations[{i}]"
        rects.append((name, decoration.bbox))
        if decoration.points is not None and not convex_polygon(
            [
                (point.x * decoration.bbox.w, point.y * decoration.bbox.h)
                for point in decoration.points
            ]
        ):
            report("decoration", f"{name} must be a convex polygon in drawing order")
    for name, rect in rects:
        if not _inside(rect, canvas):
            report("canvas", f"{name} lies outside 1080x1350")
    for name, rect in [*text_rects, ("logo_zone", logo)]:
        # Redesigned layouts deliberately optically align text across the nominal margins.
        if not t.decorations and not _inside(rect, margins):
            report("margins", f"{name} lies outside the inset canvas")

    roles: set[str] = set()
    headlines = [slot for slot in t.text_slots if slot.role == "headline"]
    for slot in t.text_slots:
        if slot.role in roles:
            report("roles", f"duplicate {slot.role} slot")
        roles.add(slot.role)
    if not headlines:
        report("roles", "a headline slot is required")
    for slot in headlines:
        if not slot.required:
            report("roles", "headline must have required=true")

    for (a_name, a), (b_name, b) in combinations(text_rects, 2):
        if boxes_intersect(a, b):
            report("no overlap", f"{a_name} intersects {b_name}")
    for name, rect in text_rects:
        if boxes_intersect(rect, logo):
            report("no overlap", f"{name} intersects logo_zone")

    safe_zones = list(t.text_safe_zones)
    if t.panel is not None:
        safe_zones.append(t.panel.bbox)
    for slot in t.text_slots:
        if not any(_inside(slot.bbox, zone) for zone in safe_zones):
            report("safe", f"{slot.role} is not inside a safe zone or panel")
        size = max(MIN_FONT_SIZE, slot.font_size_min)
        box, usable_lines = copy_geometry(slot)
        char_width = slot_style(slot).measure(size)("M" if slot.case == "upper" else "m")
        capacity = usable_lines * floor(box.w / max(1, char_width))
        if slot.max_chars > capacity:
            report(
                "fit width", f"{slot.role} max_chars {slot.max_chars} exceeds capacity {capacity}"
            )
        if usable_lines < 1 or (
            not t.decorations and slot.max_lines * slot.font_size_max * slot.line_height > box.h
        ):
            report("fit height", f"{slot.role} lines exceed bbox height")
        if size > slot.font_size_max:
            report("fit height", f"{slot.role} font size floor exceeds font_size_max")

    if t.preferred_background_mode == "asset" and t.panel is not None and t.photo_slot is None:
        report("photo", "asset-preferred templates with a panel require photo_slot")
    if t.photo_slot is not None and not t.decorations:
        photo_exclusions = [*text_rects, ("logo_zone", logo)]
        if t.panel is not None:
            photo_exclusions.append(("panel", t.panel.bbox))
        for name, rect in photo_exclusions:
            if boxes_intersect(t.photo_slot.bbox, rect):
                report("photo", f"photo_slot intersects {name}")

    if (t.scrim.mode == "none") != (t.scrim.bbox is None):
        report("scrim", "mode none requires a null bbox; band and gradient require a bbox")
    if t.scrim.mode != "none" and t.scrim.bbox is not None:
        for slot in headlines:
            if not _inside(slot.bbox, t.scrim.bbox):
                report("scrim", "scrim bbox does not contain the headline")

    if t.preferred_background_mode not in t.background_modes:
        report("modes", "preferred_background_mode is not in background_modes")
    logo_height = 72 if t.decorations else 80
    if logo.w < 160 or logo.h < logo_height:
        report("logo size", f"logo_zone must be at least 160x{logo_height}")
    word_capacity = sum(ceil(slot.max_chars / 5) for slot in t.text_slots)
    if not 1 <= t.max_total_words <= word_capacity:
        report("words", f"max_total_words must be between 1 and {word_capacity}")
    return problems


def _read_json(path: Path) -> object:
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise TemplateError(f"{path.stem}: file: {exc}") from exc
    return raw


def _model_errors(template_id: str, exc: ValidationError) -> list[str]:
    return [
        f"{template_id}: schema: {'.'.join(map(str, error['loc']))}: {error['msg']}"
        for error in exc.errors()
    ]


def load_catalogue(directory: Path = CATALOGUE_DIR) -> TemplateCatalogue:
    """Validate every indexed file against Draft 2020-12, the model and geometry."""
    try:
        index = _CatalogueIndex.model_validate(_read_json(directory / "catalogue.json"))
    except ValidationError as exc:
        raise TemplateError("\n".join(_model_errors("catalogue", exc))) from exc
    schema = _read_json(_SCHEMA_PATH)
    if not isinstance(schema, dict):
        raise TemplateError("poster_template: schema: expected a schema object")
    validator = Draft202012Validator(schema)
    problems: list[str] = []
    templates: dict[str, PosterTemplate] = {}
    seen: set[str] = set()
    for template_id in index.templates:
        if template_id in seen:
            problems.append(f"{template_id}: catalogue: duplicate template ID")
            continue
        seen.add(template_id)
        try:
            raw = _read_json(directory / f"{template_id}.json")
        except TemplateError as exc:
            problems.append(str(exc))
            continue
        schema_problems = [
            f"{template_id}: schema: {'.'.join(map(str, error.absolute_path))}: {error.message}"
            for error in validator.iter_errors(raw)
        ]
        if schema_problems:
            problems.extend(schema_problems)
            continue
        try:
            template = PosterTemplate.model_validate(raw)
        except ValidationError as exc:
            problems.extend(_model_errors(template_id, exc))
            continue
        if template.template_id != template_id:
            problems.append(f"{template_id}: catalogue: file declares ID {template.template_id}")
        problems.extend(check_template(template))
        templates[template_id] = template
    if problems:
        raise TemplateError("\n".join(problems))
    return TemplateCatalogue(index.catalogue_version, MappingProxyType(templates))


@cache
def default_catalogue() -> TemplateCatalogue:
    """Load the shipped catalogue once, independently of the process cwd."""
    return load_catalogue()
