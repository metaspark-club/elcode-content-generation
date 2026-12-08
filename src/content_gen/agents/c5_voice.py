"""C5: score caption voice and prepare failed candidates for revision (doc 12 / #62)."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import cast

from pydantic import ValidationError

from content_gen.contracts.boundary import ContractViolation
from content_gen.contracts.generated.operations.generate_captions_result_schema import Brief
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import Context, strings
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import ValidationDiagnostic, call_structured
from content_gen.prompts.untrusted import wrap_untrusted
from content_gen.prompts.views import compile_context

from .c5_checks import (
    EVIDENCE_ID_CODE,
    EVIDENCE_ID_ERROR,
    TONE_DIAL_CODE,
    VoiceEvidenceError,
    code_hard_fails,
    evidence_spans,
    ground_scores,
    model_score_schema,
)
from .caption_types import CaptionSet

_MODEL_SCHEMA = model_score_schema()


@dataclass(frozen=True, slots=True)
class C5Result:
    scores: tuple[dict[str, object], ...]
    passed: Mapping[str, bool]
    revision_lines: Mapping[str, list[str]]
    attempts: int
    warnings: tuple[str, ...] = ()


def best_effort(results_by_round: Sequence[C5Result]) -> tuple[C5Result, list[str]]:
    """Prefer the earliest round on a tie; warn if the chosen round has no survivor."""
    best = max(results_by_round, key=lambda r: fmean(cast(int, s["overall"]) for s in r.scores))
    warnings = list(best.warnings)
    if not any(best.passed.values()):
        warnings.append("voice confidence: low")
    return best, warnings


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
    texts = {candidate.angle_id: candidate.caption for candidate in captions.candidates}
    evidence = {angle: evidence_spans(angle, caption) for angle, caption in texts.items()}
    documents = [
        wrap_untrusted(
            "document",
            "\n".join(f"{key}: {' '.join(excerpt.split())}" for key, excerpt in choices.items()),
            attrs={"id": angle},
        )
        for angle, choices in evidence.items()
    ]
    formatting = "\n".join(
        f"{len(c.caption)} characters and {c.caption.count('\n')} line breaks"
        for c in captions.candidates
    )
    prompt = prompts.resolve("caption.voice_critic@1.3.0")
    task = (
        prompt.user_template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(
            brief=wrap_untrusted("note", json.dumps(projection, ensure_ascii=False)),
            candidates="\n".join(documents),
            formatting=formatting,
        )
    )
    task += "\nIf no golden anchors are supplied, judge voice using the available voice guidance."
    context = compile_context(
        "C5", inp, system_text=prompt.system_text, task=task, output_schema=_MODEL_SCHEMA
    )
    # Only the renderer can open a document tag; anchor payloads are XML-escaped.
    has_golden = re.search(
        r'<untrusted_document id="[^"]*">\nGolden: ', context.blocks["exemplars"].text
    )
    warnings = () if has_golden else ("voice confidence: low (no voice anchors)",)
    messages = assemble(PromptParts(prompt, context.blocks, task, _MODEL_SCHEMA))
    call = models.resolve_call(prompt)
    grounded: list[dict[str, object]] = []

    def validate_scores(value: dict[str, object]) -> list[str | ValidationDiagnostic]:
        nonlocal grounded
        try:
            grounded = ground_scores(value, evidence, ctx)
        except VoiceEvidenceError as exc:
            return [exc.reason]
        except (ContractViolation, ValidationError) as exc:
            return [str(exc)]
        return []

    output = await call_structured(
        model,
        call,
        messages,
        _MODEL_SCHEMA,
        guided=models.endpoint(call.model_alias).supports_guided_json,
        semantic=validate_scores,
        safe_semantic_error=lambda error: error == EVIDENCE_ID_ERROR,
        safe_semantic_codes={EVIDENCE_ID_CODE, TONE_DIAL_CODE},
    )
    by_angle = {str(score["candidate"]): score for score in grounded}
    scores: list[dict[str, object]] = []
    passed: dict[str, bool] = {}
    revision_lines: dict[str, list[str]] = {}
    for angle, caption in texts.items():
        score = by_angle[angle]
        reasons = strings(score["hard_fail"])
        edits = strings(score["fix"])
        for reason, edit in code_hard_fails(caption, ctx):
            if reason not in reasons:
                reasons.append(reason)
            if edit not in edits:
                edits.append(edit)
        scores.append({**score, "hard_fail": reasons})
        passed[angle] = cast(int, score["overall"]) >= 70 and not reasons
        if not passed[angle]:
            revision_lines[angle] = [f"{angle}: {fix}" for fix in edits]
    return C5Result(tuple(scores), passed, revision_lines, output.attempts, warnings)
