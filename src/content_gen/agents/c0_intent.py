"""Caption entry paths (doc 12 C0): buttons bypass the model; free text gets one repair."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import records, strings
from content_gen.prompts.core_rules import FINAL_REMINDER
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.semantic import not_english
from content_gen.prompts.structured import call_structured
from content_gen.prompts.views import compile_context

from .c0_checks import Options, intent_schema, intent_validator, missing_claims


@dataclass(frozen=True)
class ButtonRequest:
    text: str
    intent: dict[str, object]


type Status = Literal["ready", "clarify", "unsupported_language"]


@dataclass(frozen=True)
class C0Result:
    status: Status
    intent: dict[str, object]
    clarifying_question: str | None
    needs_input: list[str]
    assumptions: list[str]
    attempts: int


def _base_intent(options: Options, topic: str) -> dict[str, object]:
    return {
        "platform": options.default_platform,
        "segment_id": options.default_segment,
        "language": "en",
        "unsupported_language_detected": False,
        "format": None,
        "pillar_id": None,
        "campaign_id": None,
        "objective_id": None,
        "cta_id": None,
        "topic": topic,
        "explicit_facts_mentioned": [],
        "constraints_in_request": [],
        "tone_overrides": [],
        "requested_claims": [],
        "ambiguities": [],
        "clarifying_question": None,
        "assumptions": [],
    }


def build_button_request(
    snapshot: Mapping[str, object],
    *,
    platform: str,
    pillar_id: str,
    campaign_id: str | None = None,
    segment_id: str | None = None,
    objective_id: str | None = None,
    cta_id: str | None = None,
) -> ButtonRequest:
    options = Options.from_snapshot(snapshot)
    segment_id = options.default_segment if segment_id is None else segment_id
    selection = dict(
        platform=platform,
        pillar_id=pillar_id,
        campaign_id=campaign_id,
        segment_id=segment_id,
        objective_id=objective_id,
        cta_id=cta_id,
    )
    if errors := options.errors(selection):
        raise ValueError("; ".join(errors))
    labels = options.labels
    pillar = labels["pillar_id"][pillar_id]
    campaign = f' within the campaign "{labels["campaign_id"][campaign_id]}"' if campaign_id else ""
    segment = labels["segment_id"][segment_id] if segment_id else "none"
    objective = labels["objective_id"][objective_id] if objective_id else "none"
    action = labels["cta_id"][cta_id] if cta_id else "none"
    text = (
        f'Create a {platform} post for the content pillar "{pillar}"{campaign}. '
        f"Audience: {segment}. Objective: {objective}. Desired action: {action}. Language: English."
    )
    intent = _base_intent(options, pillar) | selection
    intent_validator().validate(intent)
    return ButtonRequest(text, intent)


async def parse_intent(
    request_text: str,
    snapshot: Mapping[str, object],
    *,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
) -> C0Result:
    options = Options.from_snapshot(snapshot)
    if not_english({"request": request_text}):
        intent = _base_intent(options, "Unsupported language")
        intent["unsupported_language_detected"] = True
        intent_validator().validate(intent)
        return C0Result("unsupported_language", intent, None, [], [], 0)

    prompt = prompts.resolve("caption.intent_parser@1.0.0")
    call = models.resolve_call(prompt)
    task = (
        prompt.user_template.rstrip().removesuffix(FINAL_REMINDER).format(options=options.render())
    )
    schema = intent_schema()
    inp = RenderInput(
        snapshot,
        Selection(
            platform=options.default_platform or "",
            segment_id=options.default_segment,
            brief=request_text,
        ),
    )
    context = compile_context(
        "C0", inp, system_text=prompt.system_text, task=task, output_schema=schema
    )
    messages = assemble(
        PromptParts(prompt, {**context.blocks, "user_request": context.user_request}, task, schema)
    )
    parsed = await call_structured(
        model,
        call,
        messages,
        schema,
        guided=models.endpoint(call.model_alias).supports_guided_json,
        semantic=options.errors,
    )
    intent = parsed.value
    if intent["platform"] is None:
        intent["platform"] = options.default_platform
    if intent["segment_id"] is None:
        intent["segment_id"] = options.default_segment

    status: Status = "ready"
    question = None
    needs_input: list[str] = []
    if intent["unsupported_language_detected"]:
        status = "unsupported_language"
    elif any(row["importance"] == "high" for row in records(intent["ambiguities"])):
        status = "clarify"
        question = str(
            intent["clarifying_question"] or "Which platform and audience is this post for?"
        )
    else:
        needs_input = missing_claims(intent, snapshot)
    intent["clarifying_question"] = question
    intent_validator().validate(intent)
    return C0Result(
        status, intent, question, needs_input, strings(intent["assumptions"]), parsed.attempts
    )
