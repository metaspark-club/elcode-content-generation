"""V1: choose a template and check an image plan before any background is generated."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from jsonschema import Draft202012Validator

from content_gen.agents.v1_checks import (
    BrandVisual,
    brand_visual,
    cutout_plan,
    prompt_errors,
    safe_prompt_error,
    to_fractions,
)
from content_gen.contracts.boundary import contract_registry
from content_gen.contracts.generated.internal.poster_template_schema import Bbox, PosterTemplate
from content_gen.contracts.generated.internal.v1_art_director_output_schema import (
    V1ArtDirectorModelOutput as V1ModelOutput,
)
from content_gen.pipelines.visuals.templates import default_catalogue, supports_background_mode
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import StructuredOutputError, call_structured
from content_gen.prompts.untrusted import detect_instructions, wrap_untrusted
from content_gen.prompts.views import compile_context

_SCHEMA = V1ModelOutput.model_json_schema()
_OUTPUT_REF = (
    "https://elcode.dev/contracts/content/0.1.0/operations/"
    "generate_visual_draft.result.schema.json#/$defs/v1_art_direction"
)


@dataclass(frozen=True)
class ExistingCutout:
    bbox: Bbox
    alt: str

    def describe(self) -> str:
        box = self.bbox
        placement = f"{box.x}, {box.y}, {box.w}, {box.h}"
        return f"Placement (x, y, w, h in canvas pixels): {placement}. Subject: {self.alt}"


@dataclass(frozen=True)
class ArtDirectionInput:
    caption: str
    poster_copy: Mapping[str, object]
    pillar_id: str | None
    campaign_id: str | None
    background_mode: Literal["generate", "asset", "solid"]
    template_preference: str | None
    feedback: str | None
    language: str
    existing_cutout: ExistingCutout | None = None


@dataclass(frozen=True)
class V1Result:
    output: dict[str, object]
    template: PosterTemplate
    injection_suspected: bool
    attempts: int
    prompt_ref: str


class V1Error(Exception):
    def __init__(
        self,
        code: Literal["unsupported_language", "invalid_output", "invalid_request"],
        message: str,
    ):
        self.code = code
        self.message = message
        super().__init__(message)


def _offered(inp: ArtDirectionInput) -> dict[str, PosterTemplate]:
    offered = {
        key: t
        for key, t in default_catalogue().templates.items()
        if supports_background_mode(t, inp.background_mode)
        and (inp.template_preference is None or inp.template_preference == key)
    }
    if not offered:
        raise V1Error("invalid_request", "No template matches the preference and background mode.")
    return offered


def _coords(box: Bbox) -> str:
    return ",".join(f"{value:.2f}" for value in to_fractions(box).values())


def _describe(t: PosterTemplate) -> str:
    lines = [
        f"{t.template_id} | {t.name} | {t.description}",
        "  slots: " + "; ".join(f"{s.role} {_coords(s.bbox)}" for s in t.text_slots),
        f"  logo: {t.logo_zone.anchor} {_coords(t.logo_zone.bbox)}",
        "  calm areas: " + "; ".join(_coords(b) for b in t.text_safe_zones),
    ]
    if t.photo_slot:
        lines.append(f"  photo: {_coords(t.photo_slot.bbox)}")
    if t.cutout_slot:
        lines.append(f"  cut-out: {_coords(t.cutout_slot.bbox)}")
    if t.panel:
        lines.append(f"  panel: {_coords(t.panel.bbox)}")
    return "\n".join(lines)


def _named_snapshot(snapshot: Mapping[str, object], brand: BrandVisual) -> Mapping[str, object]:
    """Supply missing colour names to the visual identity renderer without mutating input."""
    fields = mapping(snapshot.get("fields"))
    names = {code: name for name, code in brand.colours}
    colours = []
    for item in records(fields.get("s6.colours")):
        code = str(item.get("hex", "")).upper()
        if code in names and not str(item.get("name") or "").strip():
            item = {**item, "name": names[code]}
        colours.append(item)
    return {**snapshot, "fields": {**fields, "s6.colours": colours}}


def _output(
    draft: V1ModelOutput,
    t: PosterTemplate,
    slots: Mapping[str, object],
    snapshot: Mapping[str, object],
    suspected: bool,
    existing_cutout: ExistingCutout | None,
) -> dict[str, object]:
    cutout, warning = cutout_plan(draft, t, snapshot)
    warnings = [w.root for w in draft.warnings]
    if warning:
        warnings.append(warning)
    calm_areas = list(t.text_safe_zones)
    if existing_cutout is not None:
        calm_areas.append(existing_cutout.bbox)
    elif cutout.needed and t.cutout_slot is not None:
        calm_areas.append(t.cutout_slot.bbox)
    if suspected:
        warnings.append("Ignored instructions in the provided text.")
    return {
        "template_id": t.template_id,
        "layout_intent": {
            "focal_point": draft.focal_point.model_dump(),
            "subject_box": to_fractions(t.cutout_slot.bbox)
            if cutout.needed and t.cutout_slot is not None
            else draft.subject_box.model_dump()
            if draft.subject_box
            else None,
            "text_regions": [
                {"slot": s.role, "bbox": to_fractions(s.bbox)}
                for s in t.text_slots
                if slots.get(s.role) is not None
            ],
            "calm_regions": [{"bbox": to_fractions(b)} for b in calm_areas],
            "logo_zone": t.logo_zone.anchor,
        },
        "cutout": cutout.model_dump(),
        "background": {
            **draft.background.model_dump(),
            "palette": [c.root.upper() for c in draft.background.palette],
            "aspect": "4:5",
        },
        "scrim": draft.scrim.model_dump(),
        "alt_text_draft": draft.alt_text_draft,
        "rationale": draft.rationale,
        "warnings": warnings,
        "needs_input": [n.root for n in draft.needs_input],
    }


async def direct_art(
    inp: ArtDirectionInput,
    snapshot: Mapping[str, object],
    *,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
) -> V1Result:
    if inp.language != "en":
        raise V1Error("unsupported_language", "Art direction requires an English caption.")
    offered = _offered(inp)
    slots = mapping(inp.poster_copy.get("slots"))
    poster_text = "\n".join(
        f"{role}: {mapping(slot)['text']}"
        for role in ("headline", "subhead", "cta", "tag")
        if (slot := slots.get(role)) is not None
    )
    suspected = any(
        detect_instructions(ref, text) is not None
        for ref, text in (
            ("approved_caption", inp.caption),
            ("poster_slots", poster_text),
            ("feedback", inp.feedback or ""),
        )
    )
    prompt = prompts.latest("visual.art_director")
    task = (
        prompt.user_template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(
            caption=wrap_untrusted("document", inp.caption),
            poster_slots=wrap_untrusted("document", poster_text),
            templates="\n".join(_describe(t) for t in offered.values()),
            background_mode=inp.background_mode,
            feedback=wrap_untrusted("comment", inp.feedback)
            if inp.feedback is not None
            else "none",
        )
    )
    if inp.existing_cutout is not None:
        task += (
            "\n<existing_cutout>\n"
            + wrap_untrusted("document", inp.existing_cutout.describe())
            + "\n</existing_cutout>"
        )
    brand = brand_visual(snapshot)
    selection = Selection(pillar_id=inp.pillar_id, campaign_id=inp.campaign_id)
    context = compile_context(
        "V1",
        RenderInput(_named_snapshot(snapshot, brand), selection),
        system_text=prompt.system_text,
        task=task,
        output_schema=_SCHEMA,
    )

    def check(value: dict[str, object]) -> list[str]:
        draft = V1ModelOutput.model_validate(value)
        return prompt_errors(
            draft, offered_ids=offered.keys(), template=offered.get(draft.template_id), brand=brand
        )

    call = models.resolve_call(prompt)
    try:
        result = await call_structured(
            model,
            call,
            assemble(PromptParts(prompt, context.blocks, task, _SCHEMA)),
            _SCHEMA,
            guided=models.endpoint(call.model_alias).supports_guided_json,
            semantic=check,
            safe_semantic_error=lambda error: safe_prompt_error(error, brand),
        )
    except StructuredOutputError as exc:
        raise V1Error("invalid_output", "; ".join(exc.errors)) from exc
    draft = V1ModelOutput.model_validate(result.value)
    template = offered[draft.template_id]
    output = _output(draft, template, slots, snapshot, suspected, inp.existing_cutout)
    Draft202012Validator({"$ref": _OUTPUT_REF}, registry=contract_registry()).validate(output)
    return V1Result(output, template, suspected, result.attempts, call.prompt_ref)
