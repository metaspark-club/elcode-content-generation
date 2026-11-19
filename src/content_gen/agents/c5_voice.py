"""C5: score caption voice and prepare failed candidates for revision (doc 12 / #62)."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import cast

from content_gen.contracts.generated.operations.generate_captions_result_schema import Brief
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import Context, records, strings
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import call_structured
from content_gen.prompts.untrusted import wrap_untrusted
from content_gen.prompts.views import compile_context

from .c5_checks import VoiceCritique, code_hard_fails, score_errors
from .caption_types import CaptionSet

_MODEL_SCHEMA = VoiceCritique.model_json_schema()


@dataclass(frozen=True, slots=True)
class C5Result:
    scores: tuple[dict[str, object], ...]
    passed: Mapping[str, bool]
    revision_lines: Mapping[str, list[str]]
    attempts: int


def best_effort(results_by_round: Sequence[C5Result]) -> tuple[C5Result, list[str]]:
    """Prefer the earliest round on a tie; warn if the chosen round has no survivor."""
    best = max(results_by_round, key=lambda r: fmean(cast(int, s["overall"]) for s in r.scores))
    return best, [] if any(best.passed.values()) else ["voice confidence: low"]


async def critique_voice(
    captions: CaptionSet,
    brief: Mapping[str, object],
    snapshot: Mapping[str, object],
    *,
    platform: str,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
) -> C5Result:
    plan = Brief.model_validate(brief)
    inp = RenderInput(snapshot, Selection(segment_id=plan.segment_id, platform=platform))
    ctx = Context(inp)

    def filtered(text: str) -> str:
        return "" if ctx.blocked_text(text) else text

    projection = {
        "central_message": filtered(plan.central_message),
        "segment_id": filtered(plan.segment_id),
        "angles": [filtered(angle.name) for angle in plan.angles],
    }
    documents = [
        wrap_untrusted("document", f"{c.hook} | {c.caption} | {c.cta}", attrs={"id": c.angle_id})
        for c in captions.candidates
    ]
    prompt = prompts.resolve("caption.voice_critic@1.0.0")
    task = (
        prompt.user_template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(
            brief=wrap_untrusted("note", json.dumps(projection, ensure_ascii=False)),
            candidates="\n".join(documents),
        )
    )
    context = compile_context(
        "C5", inp, system_text=prompt.system_text, task=task, output_schema=_MODEL_SCHEMA
    )
    messages = assemble(PromptParts(prompt, context.blocks, task, _MODEL_SCHEMA))
    texts = {c.angle_id: c.caption for c in captions.candidates}
    call = models.resolve_call(prompt)
    output = await call_structured(
        model,
        call,
        messages,
        _MODEL_SCHEMA,
        guided=models.endpoint(call.model_alias).supports_guided_json,
        semantic=lambda value: score_errors(value, "schemas/" + prompt.output_schema, texts, ctx),
    )
    by_angle = {str(s["candidate"]): s for s in records(output.value["scores"])}
    scores: list[dict[str, object]] = []
    passed: dict[str, bool] = {}
    revision_lines: dict[str, list[str]] = {}
    for angle, caption in texts.items():
        score = by_angle[angle]
        reasons = strings(score["hard_fail"])
        for reason in code_hard_fails(caption, ctx):
            if reason not in reasons:
                reasons.append(reason)
        scores.append({**score, "hard_fail": reasons})
        passed[angle] = cast(int, score["overall"]) >= 70 and not reasons
        if not passed[angle]:
            revision_lines[angle] = [f"{angle}: {fix}" for fix in strings(score["fix"])]
    return C5Result(tuple(scores), passed, revision_lines, output.attempts)
