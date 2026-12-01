"""C2: rerank the app's pre-retrieved evidence for a C1 brief (decision #24)."""

import json
from collections.abc import Mapping
from dataclasses import dataclass

from jsonschema import Draft202012Validator

from content_gen.contracts.boundary import contract_registry
from content_gen.contracts.generated.operations.generate_captions_result_schema import (
    Brief,
    EvidenceSelection,
)
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import Context, records
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import call_structured
from content_gen.prompts.untrusted import wrap_untrusted
from content_gen.prompts.views import compile_context

from .c2_checks import candidate_index, selection_errors, unique_candidates

_MODEL_SCHEMA = EvidenceSelection.model_json_schema()
_CONTRACT_BASE = "https://elcode.dev/contracts/content/0.1.0/"


@dataclass(frozen=True, slots=True)
class C2Result:
    selection: dict[str, object]
    fact_ids: tuple[str, ...]
    passage_ids: tuple[str, ...]
    asset_ids: tuple[str, ...]
    attempts: int


async def select_evidence(
    brief: Mapping[str, object],
    snapshot: Mapping[str, object],
    *,
    platform: str,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
) -> C2Result:
    prompt = prompts.resolve("caption.evidence_selector@1.0.0")
    plan = Brief.model_validate(brief)
    candidates = unique_candidates(snapshot)
    inp = RenderInput(
        {**snapshot, "retrieval_candidates": candidates},
        Selection(
            segment_id=plan.segment_id,
            pillar_id=plan.pillar_id,
            platform=platform,
            fact_ids=tuple(str(f["fact_id"]) for f in candidates["facts"]),
        ),
        canonical_strategy_ids=True,
    )
    ctx = Context(inp)

    def filtered(text: str) -> str:
        return "" if ctx.blocked_text(text) else text

    projection = {
        "central_message": filtered(plan.central_message),
        "segment_id": filtered(plan.segment_id),
        "pillar_id": filtered(plan.pillar_id),
        "angles": [filtered(angle.name) for angle in plan.angles],
        "platform": filtered(platform),
    }
    task = (
        prompt.user_template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(brief=wrap_untrusted("note", json.dumps(projection, ensure_ascii=False)))
    )
    context = compile_context(
        "C2",
        inp,
        system_text=prompt.system_text,
        task=task,
        output_schema=_MODEL_SCHEMA,
    )
    index = candidate_index(context.blocks)
    messages = assemble(PromptParts(prompt, context.blocks, task, _MODEL_SCHEMA))
    call = models.resolve_call(prompt)
    output = await call_structured(
        model,
        call,
        messages,
        _MODEL_SCHEMA,
        guided=models.endpoint(call.model_alias).supports_guided_json,
        semantic=lambda value: selection_errors(value, index),
    )
    selection = dict(output.value)
    chosen = [index[str(item["id"])] for item in records(selection["selected"])]
    for group in ("selected", "rejected"):
        selection[group] = [
            {**item, "id": index[str(item["id"])].real_id} for item in records(selection[group])
        ]
    Draft202012Validator(
        {"$ref": _CONTRACT_BASE + prompt.output_schema}, registry=contract_registry()
    ).validate(selection)
    return C2Result(
        selection=selection,
        fact_ids=tuple(item.real_id for item in chosen if item.kind == "fact"),
        passage_ids=tuple(item.real_id for item in chosen if item.kind == "passage"),
        asset_ids=tuple(item.real_id for item in chosen if item.kind == "asset"),
        attempts=output.attempts,
    )
