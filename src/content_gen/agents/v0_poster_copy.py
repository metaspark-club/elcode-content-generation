"""V0: plan checked poster layers from an approved caption and a selected template."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from content_gen.agents.v0_checks import (
    drop_optional_slots,
    finalize,
    poster_word_cap,
    safe_slot_error,
    slot_errors,
)
from content_gen.contracts.boundary import validate_payload
from content_gen.contracts.generated.internal.poster_template_schema import PosterTemplate
from content_gen.contracts.generated.internal.v0_poster_copy_output_schema import (
    V0PosterCopyPlannerModelOutput as V0ModelOutput,
)
from content_gen.pipelines.visuals.design import VISUAL_RESULT_SCHEMA
from content_gen.pipelines.visuals.text_layout import copy_geometry
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import (
    StructuredOutputError,
    ValidationDiagnostic,
    call_structured,
)
from content_gen.prompts.untrusted import detect_instructions, wrap_untrusted
from content_gen.prompts.views import compile_context

_SCHEMA = V0ModelOutput.model_json_schema()
_SAFE_SLOT_CODE = "semantic:v0_slot"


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
    def __init__(self, code: Literal["unsupported_language", "invalid_output"], message: str):
        self.code = code
        self.message = message
        super().__init__(message)


def _slot_lines(template: PosterTemplate) -> str:
    lines = []
    present = {slot.role for slot in template.text_slots}
    for slot in template.text_slots:
        requirement = "required" if slot.required else "optional"
        _, max_lines = copy_geometry(slot)
        unit = "line" if max_lines == 1 else "lines"
        lines.append(f"{slot.role} ({requirement}): max {slot.max_chars} chars, {max_lines} {unit}")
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
    word_cap = poster_word_cap(inp.template, snapshot)

    prompt = prompts.resolve("visual.poster_copy_planner@1.1.0")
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
    checked_draft: V0ModelOutput | None = None

    def check_slots(value: dict[str, object]) -> list[ValidationDiagnostic]:
        nonlocal checked_draft
        checked_draft = V0ModelOutput.model_validate(value)
        return [
            ValidationDiagnostic(
                _SAFE_SLOT_CODE if safe_slot_error(error) else "semantic:v0_slot_local",
                "$",
                error,
            )
            for error in slot_errors(checked_draft, inp.caption, inp.template, word_cap)
        ]

    try:
        result = await call_structured(
            model,
            call,
            assemble(PromptParts(prompt, context.blocks, task, _SCHEMA)),
            _SCHEMA,
            guided=models.endpoint(call.model_alias).supports_guided_json,
            semantic=check_slots,
            safe_semantic_codes={_SAFE_SLOT_CODE},
        )
    except StructuredOutputError as exc:
        # A failed schema or hidden-character check on the retry leaves the first draft cached.
        # Require the retry itself to have reached the slot checks before using that draft.
        if checked_draft is None or exc.failure_detail[-1] != f"{_SAFE_SLOT_CODE}@$":
            raise V0Error("invalid_output", "; ".join(exc.errors)) from exc
        fallback = drop_optional_slots(
            checked_draft, inp.caption, inp.template, word_cap, exc.errors
        )
        if fallback is None:
            raise V0Error("invalid_output", "; ".join(exc.errors)) from exc
        draft, attempts = fallback, exc.attempts
    else:
        draft, attempts = V0ModelOutput.model_validate(result.value), result.attempts

    output = finalize(draft, inp.caption)
    if suspected:
        output["notes"] = draft.notes + " Ignored instructions in the caption."
    validate_payload(VISUAL_RESULT_SCHEMA, output, definition="v0_poster_copy")
    return V0Result(output, suspected, attempts)
