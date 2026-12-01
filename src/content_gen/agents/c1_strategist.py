"""C1: plan one post with the locked strategist prompt (doc 12 / #58)."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from jsonschema import Draft202012Validator

from content_gen.contracts.boundary import contract_registry
from content_gen.contracts.generated.operations.generate_captions_result_schema import Brief, Intent
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import Context, mapping, records, strings
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import call_structured
from content_gen.prompts.untrusted import neutralize, wrap_untrusted
from content_gen.prompts.views import compile_context

from .c1_checks import ID_FIELDS, SAFE_PLAN_ERRORS, map_plan, plan_errors
from .c1_checks import rotation_ranking as rotation_ranking


class _CampaignPlan(Brief):
    # The contract carries campaign_id on intent, not brief. Have the model echo
    # fixed campaigns so a mismatch can be repaired before the field is projected out.
    campaign_id: str


_MODEL_SCHEMA = Brief.model_json_schema()
_CAMPAIGN_SCHEMA = _CampaignPlan.model_json_schema()
_CONTRACT_ROOT = "https://elcode.dev/contracts/content/0.1.0/"


@dataclass(frozen=True, slots=True)
class C1Result:
    brief: dict[str, object]
    aliases_used: dict[str, str]
    attempts: int
    warnings: list[str]
    needs_input: list[str]

    @property
    def status(self) -> Literal["ready", "needs_input"]:
        return "needs_input" if self.needs_input else "ready"


def _intent_projection(parsed: Intent, inp: RenderInput) -> str:
    # Format and tone overrides are open strings, not package enums. Filter them
    # before JSON escaping, and keep the projection on the data side of the boundary.
    ctx = Context(inp)
    projection = parsed.model_dump(
        include={
            "segment_id",
            "pillar_id",
            "campaign_id",
            "objective_id",
            "platform",
            "language",
        }
    )
    projection["cta_id"] = ctx.allocations.get(parsed.cta_id.root) if parsed.cta_id else None
    projection["format"] = (
        parsed.format.root if parsed.format and not ctx.blocked_text(parsed.format.root) else None
    )
    projection["tone_overrides"] = [
        v.root for v in parsed.tone_overrides if not ctx.blocked_text(v.root)
    ]
    return wrap_untrusted("note", json.dumps(projection, ensure_ascii=False))


async def plan_post(
    intent: Mapping[str, object],
    snapshot: Mapping[str, object],
    *,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
    selection_fact_ids: Sequence[str] | None = None,
) -> C1Result:
    """Keep a fitting open-pillar choice even when it departs from rotation; warn instead."""
    parsed = Intent.model_validate(intent)
    selection = Selection(
        pillar_id=parsed.pillar_id.root if parsed.pillar_id else None,
        campaign_id=parsed.campaign_id.root if parsed.campaign_id else None,
        segment_id=parsed.segment_id.root if parsed.segment_id else None,
        platform=parsed.platform or "instagram",
        brief="\n".join(
            [
                parsed.topic,
                *(f"Constraint: {v.root}" for v in parsed.constraints_in_request),
                *(f"Mentioned fact: {v.root}" for v in parsed.explicit_facts_mentioned),
            ]
        ),
        fact_ids=None if selection_fact_ids is None else tuple(selection_fact_ids),
    )
    inp = RenderInput(snapshot, selection, canonical_strategy_ids=True)
    prompt = prompts.resolve("caption.strategist@1.0.0")
    task = (
        prompt.user_template.rstrip()
        .removesuffix("Return JSON only.")
        .format(intent=_intent_projection(parsed, inp))
        .rstrip()
    )
    model_schema = _CAMPAIGN_SCHEMA if selection.campaign_id else _MODEL_SCHEMA
    # List the same snapshot IDs in the output spec as the strategy context.
    fields = mapping(snapshot.get("fields"))
    properties = dict(model_schema["properties"])
    for key, source in ID_FIELDS.items():
        properties[key] = {
            **properties[key],
            "enum": [neutralize(str(r["id"])) for r in records(fields.get(source))],
        }
    ranking = rotation_ranking(snapshot) if selection.pillar_id is None else []
    if ranking:
        properties["pillar_id"].update(
            enum=[neutralize(p) for p in ranking], description="Most under-used pillar first."
        )
    output_spec = {**model_schema, "properties": properties}
    context = compile_context(
        "C1",
        inp,
        system_text=prompt.system_text,
        task=task,
        output_schema=output_spec,
    )
    blocks = {**context.blocks, "user_request": context.user_request}
    messages = assemble(PromptParts(prompt, blocks, task, output_spec))
    aliases = {
        alias: block.aliases[alias]
        for block in (blocks["positioning"], blocks["fact_ledger"])
        for alias in block.selectable_aliases
    }
    validator = Draft202012Validator(
        {"$ref": _CONTRACT_ROOT + prompt.output_schema}, registry=contract_registry()
    )

    def semantic(plan: dict[str, object]) -> list[str]:
        errors = plan_errors(plan, intent, fields, aliases)
        if errors:
            return errors
        brief, _ = map_plan(plan, aliases)
        return [f"{e.json_path}: {e.message}" for e in validator.iter_errors(brief)]

    call = models.resolve_call(prompt)
    result = await call_structured(
        model,
        call,
        messages,
        model_schema,
        guided=models.endpoint(call.model_alias).supports_guided_json,
        semantic=semantic,
        safe_semantic_error=SAFE_PLAN_ERRORS.__contains__,
    )
    brief, used = map_plan(result.value, aliases)
    warnings = strings(brief["warnings"])
    if ranking and brief["pillar_id"] != ranking[0]:
        warnings.append(f"pillar {brief['pillar_id']} chosen over under-used {ranking[0]}")
    brief["warnings"] = warnings
    validator.validate(brief)
    return C1Result(brief, used, result.attempts, warnings, strings(brief["needs_input"]))
