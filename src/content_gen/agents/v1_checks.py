"""Doc 12 V1: deterministic checks on the image description, subject and scrim."""

import json
import re
from collections.abc import Mapping, Set
from dataclasses import dataclass
from enum import StrEnum

from content_gen.agents.v2_checks import cutout_photo, cutout_photo_rejection
from content_gen.contracts.generated.internal.poster_template_schema import Bbox, PosterTemplate
from content_gen.contracts.generated.internal.v1_art_director_output_schema import (
    Box,
    Cutout,
    V1ArtDirectorModelOutput,
)
from content_gen.operations.snapshot import image_asset_conflicts
from content_gen.ports.image import SubjectBox
from content_gen.prompts.blocks.core import mapping, records, strings
from content_gen.prompts.untrusted import detect_instructions, neutralize

_COMMON_RGB = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "grey": (200, 200, 200),
    "red": (255, 0, 0),
    "orange": (255, 128, 0),
    "yellow": (255, 255, 0),
    "green": (0, 128, 0),
    "teal": (0, 128, 128),
    "blue": (0, 0, 255),
    "navy": (0, 0, 128),
    "purple": (128, 0, 128),
    "pink": (255, 192, 203),
    "brown": (150, 75, 0),
    "beige": (245, 245, 220),
    "cream": (255, 253, 208),
    "gold": (255, 215, 0),
}


def _vocabulary(words: str) -> frozenset[str]:
    return frozenset(words.split())


TRADEMARKS = _vocabulary(
    "nike adobe apple google instagram facebook meta microsoft disney pixar marvel lego "
    "coca-cola starbucks mcdonald's ikea tesla amazon netflix ghibli"
)
PEOPLE_WORDS = _vocabulary(
    "person people man men woman women child children kid kids boy girl face faces portrait "
    "crowd hand hands human humans selfie family couple worker workers"
)
TEXT_WORDS = _vocabulary(
    "lettering letters letter typography logo logos watermark signage sign signs caption "
    "headline words writing label labels numbers digits"
)
_MOTIF_STOP = _vocabulary("generic stock baked cliché clichés cliche cliches")
_HEX = re.compile(r"#[0-9A-Fa-f]{6}")
_WORD = re.compile(r"\w+")
_NEGATION = re.compile(
    r"\b(?:no|not|without|never|avoid|none|nothing|don't|dont|isn't|aren't|free of)\b|-free\b"
)
_STYLE = re.compile(r"\b(?:style of|inspired by|by artist|artstation)\b")
_MULTI = re.compile(
    r"\b(?:collage|montage|split[ -]screen|multiple scenes|grid of images|triptych|diptych)\b"
)
_NAMED_COLOUR_PREFIX = "named colour: precede ("


class _PromptError(StrEnum):
    TEMPLATE = "template: choose an offered template_id"
    WORDS = "words: use 40 to 90 words in the background prompt"
    NEGATION = "negation: describe the image in positive terms"
    PALETTE = "palette: use brand colours for the background and scrim"
    HEX = "hex in prompt: each code must belong to the listed palette and brand"
    BRAND_NAMES = "brand names: omit brands and trademarks"
    ARTIST_STYLE = "artist style: describe the medium directly"
    PEOPLE = "people: the brand does not allow generated people"
    BAKED_TEXT = "baked text: keep lettering and logos out of the image"
    ONE_CONCEPT = "one concept: use a single scene"
    SUBJECT_CLEAR = "subject clear: move the subject outside text slots and logo zone"
    SCRIM_OPACITY = "scrim: opacity when needed must be between 0.2 and 0.8"
    SCRIM_BAND = "scrim: required for a band template"
    RATIONALE = "rationale: explain the choice in 1 to 40 words"
    ALT_TEXT = "alt text: describe the background in 1 to 25 words"


@dataclass(frozen=True)
class BrandVisual:
    colours: tuple[tuple[str, str], ...]
    brand_names: tuple[str, ...]
    people_allowed: bool
    forbidden_motifs: tuple[str, ...]


def nearest_colour_name(colour: str) -> str:
    rgb = bytes.fromhex(colour.removeprefix("#"))
    return min(
        _COMMON_RGB,
        key=lambda name: sum((a - b) ** 2 for a, b in zip(rgb, _COMMON_RGB[name], strict=True)),
    )


def brand_visual(snapshot: Mapping[str, object]) -> BrandVisual:
    fields = mapping(snapshot.get("fields"))
    colours = []
    for entry in records(fields.get("s6.colours")):
        code = entry.get("hex")
        if isinstance(code, str) and _HEX.fullmatch(code):
            name = entry.get("name")
            colours.append(
                (
                    name.strip()
                    if isinstance(name, str) and name.strip()
                    else nearest_colour_name(code),
                    code.upper(),
                )
            )
    names = [
        fields.get("p.name.display"),
        *(v.get("spelling") for v in records(fields.get("p.name.variants"))),
    ]
    people = fields.get("s6.ai.people_generation")
    return BrandVisual(
        tuple(colours),
        tuple(n.strip() for n in names if isinstance(n, str) and n.strip()),
        isinstance(people, str) and people.casefold().startswith("yes"),
        tuple(strings(fields.get("s6.ai.forbidden_motifs"))),
    )


def to_fractions(bbox: Bbox) -> dict[str, float]:
    return {
        "x": round(bbox.x / 1080, 4),
        "y": round(bbox.y / 1350, 4),
        "w": round(bbox.w / 1080, 4),
        "h": round(bbox.h / 1350, 4),
    }


def _overlaps(box: Box, region: Bbox) -> bool:
    # Compare actual edges, before presentation rounding. A zero-area subject is clear.
    return max(box.x, region.x / 1080) < min(box.x + box.w, (region.x + region.w) / 1080) and max(
        box.y, region.y / 1350
    ) < min(box.y + box.h, (region.y + region.h) / 1350)


def cutout_plan(
    draft: V1ArtDirectorModelOutput, template: PosterTemplate, snapshot: Mapping[str, object]
) -> tuple[Cutout, str | None]:
    """Drop an unusable cut-out without spending the prompt repair budget."""
    plan = draft.cutout
    if not plan.needed:
        return Cutout(needed=False, asset_id=None, reason=plan.reason), None

    def drop(reason: str) -> tuple[Cutout, str]:
        return Cutout(needed=False, asset_id=None, reason=reason), f"cutout_dropped:{reason}"

    photo = cutout_photo(snapshot, plan.asset_id)
    if reason := cutout_photo_rejection(photo):
        return drop(reason)
    if photo is not None and image_asset_conflicts(snapshot, photo.get("mask_asset_id")):
        return drop("mask_out_of_scope")
    if template.cutout_slot is None:
        return drop("template_has_no_cutout_slot")
    box = draft.subject_box
    if box is None:
        return drop("subject_box_missing")
    try:
        SubjectBox(box.x, box.y, box.w, box.h)
    except ValueError:
        return drop("subject_box_out_of_bounds_or_empty")
    if any(
        _overlaps(box, region)
        for region in (*(slot.bbox for slot in template.text_slots), template.logo_zone.bbox)
    ):
        return drop("subject_box_overlaps_text_or_logo")
    slot = template.cutout_slot.bbox
    if not (
        slot.x / 1080 <= box.x
        and slot.y / 1350 <= box.y
        and box.x + box.w <= (slot.x + slot.w) / 1080
        and box.y + box.h <= (slot.y + slot.h) / 1350
    ):
        return drop("subject_box_outside_slot")
    return plan, None


def _named_colour_error(code: str, name: str) -> str:
    message = f"{_NAMED_COLOUR_PREFIX}{code}) with its colour name"
    if name.isprintable() and detect_instructions("brand colour", name) is None:
        message += " " + json.dumps(neutralize(name), ensure_ascii=False)
    return message


def safe_prompt_error(error: str, brand: BrandVisual) -> bool:
    if error in _PromptError:
        return True
    if not error.startswith(_NAMED_COLOUR_PREFIX):
        return False
    code = error.removeprefix(_NAMED_COLOUR_PREFIX).partition(")")[0]
    if not _HEX.fullmatch(code):
        return False
    names = {code: name for name, code in brand.colours}
    if names and code not in names:
        return False
    # Match the complete template using a brand label or a code-authored fallback.
    return error == _named_colour_error(code, names.get(code) or nearest_colour_name(code))


def _colour_errors(out: V1ArtDirectorModelOutput, text: str, brand: BrandVisual) -> list[str]:
    names = {code: name for name, code in brand.colours}
    palette = {c.root.upper() for c in out.background.palette}
    errors: list[str] = []
    if names and not (palette | {out.scrim.colour.upper()}) <= names.keys():
        errors.append(_PromptError.PALETTE)
    prompt_hexes = {code.upper() for code in _HEX.findall(text)}
    if prompt_hexes - palette or (names and prompt_hexes - names.keys()):
        errors.append(_PromptError.HEX)
    for code in sorted(palette):
        name = names.get(code) or nearest_colour_name(code)
        occurrences = re.finditer(re.escape(f"({code.casefold()})"), text)
        if not any(
            name.casefold() in " ".join(text[: m.start()].split()[-4:]) for m in occurrences
        ):
            errors.append(_named_colour_error(code, name))
    return errors


def prompt_errors(
    out: V1ArtDirectorModelOutput,
    *,
    offered_ids: Set[str],
    template: PosterTemplate | None,
    brand: BrandVisual,
) -> list[str]:
    errors: list[str] = []
    if out.template_id not in offered_ids:
        errors.append(_PromptError.TEMPLATE)
    text = " ".join(out.background.prompt.casefold().split()).replace(
        "\N{RIGHT SINGLE QUOTATION MARK}", "'"
    )
    words = set(_WORD.findall(text))
    if not 40 <= len(text.split()) <= 90:
        errors.append(_PromptError.WORDS)
    if _NEGATION.search(text):
        errors.append(_PromptError.NEGATION)
    errors.extend(_colour_errors(out, text, brand))
    if any(
        re.search(rf"(?<!\w){re.escape(name.casefold())}(?!\w)", text)
        for name in (*brand.brand_names, *TRADEMARKS)
    ):
        errors.append(_PromptError.BRAND_NAMES)
    if _STYLE.search(text):
        errors.append(_PromptError.ARTIST_STYLE)
    if not brand.people_allowed and words & PEOPLE_WORDS:
        errors.append(_PromptError.PEOPLE)
    if words & TEXT_WORDS:
        errors.append(_PromptError.BAKED_TEXT)
    if _MULTI.search(text):
        errors.append(_PromptError.ONE_CONCEPT)
    stems = {w.removesuffix("s") for w in words}
    for motif in brand.forbidden_motifs:
        parts = {
            w.removesuffix("s") for w in _WORD.findall(motif.casefold()) if w not in _MOTIF_STOP
        }
        if parts and parts <= stems:
            errors.append(f"forbidden motif: {motif}")
    if template and out.subject_box is not None and not out.cutout.needed:
        regions = [s.bbox for s in template.text_slots] + [template.logo_zone.bbox]
        if any(_overlaps(out.subject_box, r) for r in regions):
            errors.append(_PromptError.SUBJECT_CLEAR)
    if out.scrim.needed and not 0.2 <= out.scrim.opacity <= 0.8:
        errors.append(_PromptError.SCRIM_OPACITY)
    if template and template.scrim.mode == "band" and not out.scrim.needed:
        errors.append(_PromptError.SCRIM_BAND)
    if not 1 <= len(out.rationale.split()) <= 40:
        errors.append(_PromptError.RATIONALE)
    if not 1 <= len(out.alt_text_draft.split()) <= 25:
        errors.append(_PromptError.ALT_TEXT)
    return errors
