"""Ask a single clarification without projecting any snapshot context."""

from content_gen.agents.c9_checks import clarification_errors
from content_gen.contracts.generated.internal.c9_clarifier_output_schema import (
    C9ClarifierModelOutput,
)
from content_gen.contracts.generated.operations.clarify_request_schema import Input as ClarifyInput
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import StructuredResult, call_structured
from content_gen.prompts.untrusted import wrap_untrusted

__all__ = ["ClarifyInput", "clarify"]

_SCHEMA = C9ClarifierModelOutput.model_json_schema()


async def clarify(
    inp: ClarifyInput, *, model: ModelPort, prompts: PromptRegistry, models: ModelRegistry
) -> StructuredResult:
    prompt = prompts.resolve("caption.clarifier@1.0.0")
    fields = (
        ("request", inp.context.request),
        ("comment", inp.context.comment),
        ("design_summary", inp.context.design_summary),
    )
    context = "\n".join(
        wrap_untrusted("comment" if key == "comment" else "note", text, attrs={"field": key})
        for key, text in fields
        if text is not None
    )
    task = (
        prompt.user_template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(ambiguity=wrap_untrusted("note", inp.ambiguity), context=context)
    )
    call = models.resolve_call(prompt)
    return await call_structured(
        model,
        call,
        assemble(PromptParts(prompt, {}, task, _SCHEMA)),
        _SCHEMA,
        guided=models.endpoint(call.model_alias).supports_guided_json,
        semantic=clarification_errors,
    )
