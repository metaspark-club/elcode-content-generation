"""C8: rewrite one field against the visible subset of the public ledger."""

from collections.abc import Mapping
from dataclasses import dataclass

from content_gen.agents.c8_checks import field_errors
from content_gen.contracts.generated.internal.c8_field_rewriter_output_schema import (
    C8FieldRewriterModelOutput,
)
from content_gen.contracts.generated.operations.rewrite_caption_field_request_schema import (
    Input as FieldRewriteInput,
)
from content_gen.contracts.generated.operations.rewrite_caption_field_result_schema import Option
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import call_structured
from content_gen.prompts.untrusted import wrap_untrusted
from content_gen.prompts.views import compile_context

__all__ = ["C8Result", "FieldRewriteInput", "rewrite_field"]

_SCHEMA = C8FieldRewriterModelOutput.model_json_schema()


@dataclass(frozen=True)
class C8Result:
    options: tuple[Option, ...]
    warnings: tuple[str, ...]
    fact_ids: frozenset[str]
    attempts: int


async def rewrite_field(
    inp: FieldRewriteInput,
    snapshot: Mapping[str, object],
    *,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
    revision_instructions: str | None = None,
) -> C8Result:
    prompt = prompts.resolve("caption.field_rewriter@1.0.0")
    field = (
        f'<field role="{inp.field_role}" max_chars="{inp.max_chars}" language="{inp.language}">\n'
        + wrap_untrusted("document", inp.current_text)
        + "\n</field>"
    )
    task = (
        prompt.user_template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(
            field=field,
            caption=wrap_untrusted("document", inp.caption),
            comment=wrap_untrusted("comment", inp.comment),
        )
    )
    if revision_instructions:
        # Critic diagnostics can include quoted claims and model-proposed fixes.
        task += (
            "\n<revision_instructions>\n"
            + wrap_untrusted("note", revision_instructions)
            + "\n</revision_instructions>"
        )
    retrieval = mapping(snapshot.get("retrieval_candidates"))
    selection = Selection(
        fact_ids=tuple(str(f["fact_id"]) for f in records(retrieval.get("facts")))
    )
    context = compile_context(
        "C8",
        RenderInput(snapshot, selection),
        system_text=prompt.system_text,
        task=task,
        output_schema=_SCHEMA,
    )
    ledger = context.blocks["fact_ledger"]
    aliases = {alias: ledger.aliases[alias] for alias in ledger.selectable_aliases}
    call = models.resolve_call(prompt)
    result = await call_structured(
        model,
        call,
        assemble(PromptParts(prompt, context.blocks, task, _SCHEMA)),
        _SCHEMA,
        guided=models.endpoint(call.model_alias).supports_guided_json,
        semantic=lambda v: field_errors(v, inp.current_text, inp.max_chars, aliases),
    )
    draft = C8FieldRewriterModelOutput.model_validate(result.value)
    for option in draft.options:
        for claim in option.claims_used:
            claim.fact_id = aliases[claim.fact_id]
    return C8Result(
        tuple(draft.options),
        tuple(w.root for w in draft.warnings),
        frozenset(aliases.values()),
        result.attempts,
    )
