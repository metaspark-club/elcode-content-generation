"""V0: plan checked poster layers from an approved caption and a selected template."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from jsonschema import Draft202012Validator

from content_gen.agents.v0_checks import finalize, slot_errors
from content_gen.contracts.boundary import contract_registry
from content_gen.contracts.generated.internal.poster_template_schema import PosterTemplate
from content_gen.contracts.generated.internal.v0_poster_copy_output_schema import (
    V0PosterCopyPlannerModelOutput as V0ModelOutput,
)
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import mapping
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import StructuredOutputError, call_structured
from content_gen.prompts.untrusted import detect_instructions, wrap_untrusted
from content_gen.prompts.views import compile_context

_SCHEMA = V0ModelOutput.model_json_schema()
_OUTPUT_REF = (
    "https://elcode.dev/contracts/content/0.1.0/operations/"
    "generate_visual_draft.result.schema.json#/$defs/v0_poster_copy"
)


@dataclass(frozen=True)
class PosterCopyInput:
    caption: str
    fact_ids: tuple[str, ...]
    template: PosterTemplate
    language: str


@dataclass(frozen=True)
class V0Result:
    output: dict[str, object]
    injection_suspected: bool
    attempts: int


class V0Error(Exception):
    def __init__(self, code: Literal["unsupported_language", "output_invalid"], message: str):
        self.code = code
        self.message = message
        super().__init__(message)


def _slot_lines(template: PosterTemplate) -> str:
    lines = []
    present = {slot.role for slot in template.text_slots}
    for slot in template.text_slots:
        requirement = "required" if slot.required else "optional"
        unit = "line" if slot.max_lines == 1 else "lines"
        lines.append(
            f"{slot.role} ({requirement}): max {slot.max_chars} chars, {slot.max_lines} {unit}"
        )
    missing = [role for role in ("headline", "subhead", "cta", "tag") if role not in present]
    if missing:
        lines.append("not available: " + ", ".join(missing))
    return "\n".join(lines)


async def plan_poster_copy(
    inp: PosterCopyInput,
    snapshot: Mapping[str, object],
    *,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
) -> V0Result:
    if inp.language != "en":
        raise V0Error("unsupported_language", "Poster copy requires an English caption.")
    suspected = detect_instructions("approved_caption", inp.caption) is not None
    word_cap = inp.template.max_total_words
    fields = mapping(snapshot.get("fields"))
    brand_cap = mapping(fields.get("s6.layout.hierarchy")).get("max_words")
    if type(brand_cap) is int and brand_cap > 0:
        word_cap = min(word_cap, brand_cap)

    prompt = prompts.resolve("visual.poster_copy_planner@1.0.0")
    task = (
        prompt.user_template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(
            caption=wrap_untrusted("document", inp.caption),
            slots=_slot_lines(inp.template),
            max_total_words=word_cap,
        )
    )
    context = compile_context(
        "V0",
        RenderInput(snapshot, Selection(fact_ids=inp.fact_ids)),
        system_text=prompt.system_text,
        task=task,
        output_schema=_SCHEMA,
    )
    call = models.resolve_call(prompt)
    try:
        result = await call_structured(
            model,
            call,
            assemble(PromptParts(prompt, context.blocks, task, _SCHEMA)),
            _SCHEMA,
            guided=models.endpoint(call.model_alias).supports_guided_json,
            semantic=lambda v: slot_errors(
                V0ModelOutput.model_validate(v), inp.caption, inp.template, word_cap
            ),
        )
    except StructuredOutputError as exc:
        raise V0Error("output_invalid", "; ".join(exc.errors)) from exc

    draft = V0ModelOutput.model_validate(result.value)
    output = finalize(draft, inp.caption)
    if suspected:
        output["notes"] = draft.notes + " Ignored instructions in the caption."
    Draft202012Validator({"$ref": _OUTPUT_REF}, registry=contract_registry()).validate(output)
    return V0Result(output, suspected, result.attempts)
