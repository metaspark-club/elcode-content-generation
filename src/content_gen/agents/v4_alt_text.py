"""V4: propose alt text for the finished poster using its background and editable layers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from jsonschema import Draft202012Validator

from content_gen.agents.v1_checks import brand_visual
from content_gen.agents.v4_checks import (
    alt_text_errors,
    compose_alt_text,
    description_errors,
    description_limit,
    fallback_alt_text,
)
from content_gen.contracts.boundary import contract_registry
from content_gen.contracts.generated.internal.v4_alt_text_output_schema import (
    V4AltTextWriterModelOutput,
)
from content_gen.ports.model import (
    ChatMessage,
    ImageInput,
    ModelCall,
    ModelResponse,
    VisionModelPort,
)
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import StructuredOutputError, call_structured
from content_gen.prompts.untrusted import neutralize
from content_gen.prompts.views import compile_context

_SCHEMA = V4AltTextWriterModelOutput.model_json_schema()
_CONTRACT = Draft202012Validator(
    {
        "$ref": "https://elcode.dev/contracts/content/0.1.0/operations/"
        "generate_visual_draft.result.schema.json#/$defs/v4_alt_text"
    },
    registry=contract_registry(),
)
_WARNING = "Alt text was written from the poster text; please review it."


@dataclass(frozen=True)
class AltTextInput:
    poster_copy: Mapping[str, object]
    art_direction: Mapping[str, object]
    document: Mapping[str, object]
    background_image: ImageInput | None
    language: str


@dataclass(frozen=True)
class V4Result:
    alt_text: str
    fallback_used: bool
    warnings: tuple[str, ...]
    attempts: int


class V4Error(Exception):
    def __init__(
        self,
        code: Literal["unsupported_language", "invalid_request", "invalid_output"],
        message: str,
    ) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class _BoundImages:
    vision: VisionModelPort
    images: tuple[ImageInput, ...]

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        return await self.vision.chat(call, messages, self.images, json_schema)


def _poster_slots(poster_copy: Mapping[str, object]) -> dict[str, str]:
    slots = mapping(poster_copy.get("slots"))
    filled = {}
    for role in ("headline", "subhead", "cta", "tag"):
        slot = slots.get(role)
        if slot is None and role != "headline":
            continue
        text = mapping(slot).get("text")
        if not isinstance(text, str) or not text.strip():
            raise V4Error("invalid_request", f"Poster {role} requires nonblank text.")
        filled[role] = text
    return filled


def _layers(document: Mapping[str, object], snapshot: Mapping[str, object]) -> str:
    candidates = mapping(snapshot.get("retrieval_candidates"))
    photos = {p["asset_id"]: p.get("description") for p in records(candidates.get("photos"))}
    lines = []
    for layer in records(document.get("layers")):
        role, kind = layer["role"], layer["type"]
        line = f"{role} {kind}"
        if kind == "image":
            asset = mapping(layer["props"])["asset_id"]
            if role == "logo":
                line += " (brand logo)"
            line += f": {asset}"
            if description := photos.get(asset):
                line += f" ({description})"
        lines.append(line)
    return "\n".join(lines)


async def write_alt_text(
    inp: AltTextInput,
    snapshot: Mapping[str, object],
    *,
    vision: VisionModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
) -> V4Result:
    if inp.language != "en":
        raise V4Error("unsupported_language", "Poster alt text requires English.")
    slots = _poster_slots(inp.poster_copy)
    headline = slots["headline"]
    draft = inp.art_direction.get("alt_text_draft")
    if not isinstance(draft, str) or not draft.strip():
        raise V4Error("invalid_request", "Art direction requires an alt text draft.")

    prompt = prompts.resolve("visual.alt_text_writer@1.1.0")
    task = (
        prompt.user_template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(
            poster_text=neutralize("\n".join(f"{role}: {text}" for role, text in slots.items())),
            layers=neutralize(_layers(inp.document, snapshot)),
            visual_draft=neutralize(draft),
            description_limit=description_limit(headline),
        )
    )
    context = compile_context(
        "V4",
        RenderInput(snapshot, Selection()),
        system_text=prompt.system_text,
        task=task,
        output_schema=_SCHEMA,
    )
    poster_text = tuple(slots.values())
    brand_names = brand_visual(snapshot).brand_names

    def check(value: dict[str, object]) -> list[str]:
        description = V4AltTextWriterModelOutput.model_validate(value).root.alt_text
        if errors := description_errors(description, poster_text, draft):
            return errors
        alt = compose_alt_text(headline, description)
        return alt_text_errors(alt, poster_text, draft, brand_names)

    call = models.resolve_call(prompt)
    bound = _BoundImages(vision, (inp.background_image,) if inp.background_image else ())
    try:
        result = await call_structured(
            bound,
            call,
            assemble(PromptParts(prompt, context.blocks, task, _SCHEMA)),
            _SCHEMA,
            guided=models.endpoint(call.model_alias).supports_guided_json,
            semantic=check,
        )
    except StructuredOutputError as exc:
        alt = fallback_alt_text(headline, draft)
        if alt_text_errors(alt, poster_text, draft, brand_names):
            raise V4Error("invalid_output", "Invalid V4 fallback") from exc
        proposal = V4Result(alt, True, (_WARNING,), exc.attempts)
    else:
        description = V4AltTextWriterModelOutput.model_validate(result.value).root.alt_text
        proposal = V4Result(compose_alt_text(headline, description), False, (), result.attempts)
    _CONTRACT.validate({"alt_text": proposal.alt_text})
    return proposal
