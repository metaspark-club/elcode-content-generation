"""V3: prefilter generated backgrounds locally, then judge surviving seeds by storage key."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import batched
from typing import Literal, cast

from pydantic import ValidationError

from content_gen.agents.v1_checks import brand_visual, to_fractions
from content_gen.agents.v3_checks import apply_auto_fails, code_score, pick_best
from content_gen.contracts.boundary import validate_payload
from content_gen.contracts.generated.internal.v3_vision_critic_output_schema import (
    V3VisionCriticModelOutput,
)
from content_gen.contracts.generated.operations.generate_visual_draft_result_schema import (
    V1ArtDirection,
)
from content_gen.operations.concurrency import gather_ordered
from content_gen.pipelines.visuals.design import VISUAL_RESULT_SCHEMA
from content_gen.pipelines.visuals.signals import (
    BAKED_TEXT_MIN_CHARS,
    CALM_BUSYNESS_MAX,
    CodeSignals,
    Region,
    SignalError,
    compute_signals,
)
from content_gen.pipelines.visuals.templates import TemplateNotFound, default_catalogue
from content_gen.ports.image import ImageOutput
from content_gen.ports.model import (
    ChatMessage,
    ImageInput,
    ModelCall,
    ModelResponse,
    VisionModelPort,
)
from content_gen.ports.object_store import ObjectStorePort
from content_gen.ports.ocr import OcrPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.registry import PromptRegistry, PromptVersion
from content_gen.prompts.structured import StructuredOutputError, call_structured
from content_gen.prompts.views import compile_context

# Validate the raw fields first. The app contract's conditional on `pass` applies
# to the corrected judgement, not to the VLM's (potentially optimistic) vote.
_SCHEMA = V3VisionCriticModelOutput.model_json_schema()


@dataclass(frozen=True)
class CritiqueInput:
    art_direction: Mapping[str, object]
    outputs: Sequence[ImageOutput]
    language: str


@dataclass(frozen=True)
class SeedVerdict:
    seed: int
    s3_key: str
    signals: CodeSignals
    score: dict[str, object]
    judged_by: Literal["code", "vlm"]


@dataclass(frozen=True)
class V3Result:
    verdicts: tuple[SeedVerdict, ...]
    best: SeedVerdict | None
    retry_advice: str | None


class V3Error(Exception):
    def __init__(
        self,
        code: Literal["unsupported_language", "invalid_output", "invalid_request", "unavailable"],
        message: str,
    ) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class _BoundImage:
    vision: VisionModelPort
    image: ImageInput

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        return await self.vision.chat(call, messages, (self.image,), json_schema)


def _coords(box: Mapping[str, float]) -> str:
    return ", ".join(f"{box[k]:.4f}" for k in ("x", "y", "w", "h"))


def _layout(direction: Mapping[str, object]) -> tuple[list[Region], str]:
    try:
        plan = V1ArtDirection.model_validate(direction)
        template = default_catalogue().get(plan.template_id)
    except (ValidationError, TemplateNotFound) as exc:
        raise V3Error("invalid_request", "Invalid V1 art direction.") from exc
    layout = plan.layout_intent
    regions: list[Region] = [
        (f"calm {i}", r.bbox.model_dump()) for i, r in enumerate(layout.calm_regions, start=1)
    ]
    regions.extend((r.slot, r.bbox.model_dump()) for r in layout.text_regions)
    lines = ["Boxes are (x, y, w, h) fractions of the image."]
    lines.extend(f"{label}: {_coords(box)}" for label, box in regions)
    subject = _coords(layout.subject_box.model_dump()) if layout.subject_box else "none"
    lines.append(f"subject box: {subject}")
    logo = layout.logo_zone
    logo_box = _coords(to_fractions(template.logo_zone.bbox)) if logo != "none" else ""
    lines.append(f"logo zone: {logo} {logo_box}".rstrip())
    return regions, "\n".join(lines)


def _messages(
    prompt: PromptVersion, render: RenderInput, layout: str, signals: CodeSignals
) -> list[ChatMessage]:
    measurements = [
        f"ocr_chars_found: {signals.ocr_chars_found}",
        f"palette_distance: {signals.palette_distance:.2f}",
    ]
    measurements.extend(f"{label} busyness: {n:.4f}" for label, n in signals.region_busyness)
    task = (
        prompt.user_template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(layout=layout, code_signals="\n".join(measurements))
    )
    context = compile_context(
        "V3", render, system_text=prompt.system_text, task=task, output_schema=_SCHEMA
    )
    return assemble(PromptParts(prompt, context.blocks, task, _SCHEMA))


async def critique_backgrounds(
    inp: CritiqueInput,
    snapshot: Mapping[str, object],
    *,
    vision: VisionModelPort,
    ocr: OcrPort,
    store: ObjectStorePort,
    prompts: PromptRegistry,
    models: ModelRegistry,
) -> V3Result:
    if inp.language != "en":
        raise V3Error("unsupported_language", "Vision critique requires English.")
    if not inp.outputs:
        raise V3Error("invalid_request", "Vision critique requires at least one background.")
    regions, layout = _layout(inp.art_direction)
    brand = brand_visual(snapshot)
    palette = tuple(code for _, code in brand.colours)
    prompt = prompts.resolve("visual.vision_critic@1.0.0")
    call = models.resolve_call(prompt)
    render = RenderInput(snapshot, Selection())

    async def judge(output: ImageOutput) -> SeedVerdict:
        key = output.s3_key
        try:
            png = await store.get(key)
        except Exception as exc:
            raise V3Error("unavailable", "Background storage is unavailable.") from exc
        try:
            text = await ocr.read_text(key, png)
        except Exception as exc:
            raise V3Error("unavailable", "Background OCR is unavailable.") from exc
        try:
            signals = compute_signals(png, palette_hexes=palette, regions=regions, ocr_text=text)
        except SignalError as exc:
            raise V3Error("unavailable", "Image worker returned an invalid background.") from exc
        judged_by: Literal["code", "vlm"]
        if (
            signals.ocr_chars_found >= BAKED_TEXT_MIN_CHARS
            or signals.max_busyness > CALM_BUSYNESS_MAX
        ):
            score = code_score(signals, brand)
            judged_by = "code"
        else:
            bound = _BoundImage(vision, ImageInput(f"seed_{output.seed}", key))
            try:
                result = await call_structured(
                    bound,
                    call,
                    _messages(prompt, render, layout, signals),
                    _SCHEMA,
                    guided=models.endpoint(call.model_alias).supports_guided_json,
                )
            except StructuredOutputError as exc:
                raise V3Error("invalid_output", "Invalid vision judgement after repair.") from exc
            score = apply_auto_fails(result.value, signals, brand)
            judged_by = "vlm"
        validate_payload(VISUAL_RESULT_SCHEMA, score, definition="v3_vision_score")
        return SeedVerdict(output.seed, key, signals, score, judged_by)

    verdicts = []
    for batch in batched(inp.outputs, 4):
        verdicts.extend(await gather_ordered(*(judge(output) for output in batch)))
    best = pick_best(verdicts)
    advice = None
    if best is None:
        highest = max(verdicts, key=lambda v: cast(int, v.score["overall"]))
        advice = cast(str, highest.score["retry_advice"])
    return V3Result(tuple(verdicts), best, advice)
