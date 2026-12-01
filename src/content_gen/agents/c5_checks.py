"""Ground C5 rubric evidence and enforce the deterministic voice vetoes (#62, #91)."""

import re
from collections.abc import Mapping
from itertools import batched

from content_gen.agents.c4_checks import comparison_copy
from content_gen.contracts.boundary import contract_registry, validate_payload
from content_gen.contracts.generated.internal.c5_voice_critic_output_schema import (
    C5VoiceCriticModelOutput,
)
from content_gen.contracts.generated.operations.generate_captions_result_schema import OffBy
from content_gen.prompts.blocks.brand import tone_lines
from content_gen.prompts.blocks.core import Context, mapping, records, strings
from content_gen.prompts.semantic import banned_items
from content_gen.prompts.structured import ValidationDiagnostic
from content_gen.prompts.untrusted import has_hidden_chars

_MODEL_SCHEMA_ID = "https://elcode.dev/contracts/content/0.1.0/internal/c5_voice_critic_evidence.output.schema.json"
_VOICE_SCORE_SCHEMA = "schemas/internal/c5_voice_critic.output.schema.json"
EVIDENCE_ID_ERROR = "Choose a listed evidence ID from the candidate's own caption."
EVIDENCE_ID_CODE = "semantic:evidence_id_out_of_range"
TONE_DIAL_CODE = "semantic:tone_dial_without_target"


class VoiceEvidenceError(ValueError):
    """The model's scores could not be grounded in the current caption set."""

    def __init__(self, reason: str | ValidationDiagnostic) -> None:
        super().__init__(reason if isinstance(reason, str) else reason.message)
        self.reason = reason


def model_score_schema() -> dict[str, object]:
    """Return the self-contained internal schema for model-side decoding."""
    document = contract_registry().resolver().lookup(_MODEL_SCHEMA_ID).contents
    return {key: value for key, value in mapping(document).items() if key != "$id"}


def evidence_spans(angle: str, caption: str) -> dict[str, str]:
    """Cover the caption with ordered excerpts of up to twelve words."""
    return {
        f"{angle}-E{index}": caption[words[0].start() : words[-1].end()]
        for index, words in enumerate(batched(re.finditer(r"\S+", caption), 12), 1)
    }


def ground_scores(
    value: Mapping[str, object], evidence: Mapping[str, Mapping[str, str]], ctx: Context
) -> list[dict[str, object]]:
    """Resolve a shape-checked model result and validate the existing score contract."""
    scores = records(value["scores"])
    if len(scores) != len(evidence) or {score["candidate"] for score in scores} != evidence.keys():
        raise VoiceEvidenceError("Return exactly one score per candidate angle.")

    grounded: list[dict[str, object]] = []
    for index, raw_score in enumerate(scores):
        candidate = str(raw_score["candidate"])
        choices = evidence[candidate]
        dimensions: dict[str, dict[str, object]] = {}
        for name, raw_dimension in mapping(raw_score["dimensions"]).items():
            dimension = dict(mapping(raw_dimension))
            evidence_id = str(dimension.pop("evidence_id"))
            excerpt = choices.get(evidence_id)
            if excerpt is None:
                valid_ids = tuple(choices)
                valid_range = next(iter(valid_ids), "none")
                if len(valid_ids) > 1:
                    valid_range += f" to {valid_ids[-1]}"
                shown_id = repr(evidence_id[:32]) + ("..." if len(evidence_id) > 32 else "")
                message = (
                    f"{candidate} {name}: evidence_id {shown_id} is invalid. "
                    f"Valid IDs: {valid_range}."
                )
                raise VoiceEvidenceError(
                    ValidationDiagnostic(
                        EVIDENCE_ID_CODE,
                        f"$.scores[{index}].dimensions.{name}.evidence_id",
                        message,
                    ),
                )
            if has_hidden_chars(excerpt):
                raise VoiceEvidenceError(EVIDENCE_ID_ERROR)
            dimensions[name] = {**dimension, "evidence": excerpt}
        grounded.append({**raw_score, "dimensions": dimensions})

    payload = {"scores": grounded}
    validate_payload(_VOICE_SCORE_SCHEMA, payload)
    checked = C5VoiceCriticModelOutput.model_validate(payload, strict=True)
    targets = mapping(ctx.get("s5.tone.dials"))
    allowed_dials: set[str] = set()
    # Match the renderer's primary tone line, including its withheld-text filter.
    if any(
        isinstance(line, str) and not ctx.blocked_text(line)
        for line in tone_lines(ctx, primary_only=True)
    ):
        allowed_dials = {key for key in OffBy.model_fields if type(targets.get(key)) is int}
    for index, score in enumerate(checked.scores):
        offending = sorted(score.dimensions.tone_dials.off_by.model_fields_set - allowed_dials)
        if offending:
            allowed = ", ".join(sorted(allowed_dials)) or "none: use {}"
            message = (
                f"{score.candidate}: off_by has no target for {', '.join(offending)}. "
                f"Allowed dial keys: {allowed}."
            )
            raise VoiceEvidenceError(
                ValidationDiagnostic(
                    TONE_DIAL_CODE,
                    f"$.scores[{index}].dimensions.tone_dials.off_by.{offending[0]}",
                    message,
                ),
            )
        if any(not reason.root.strip() for reason in score.hard_fail):
            raise VoiceEvidenceError(f"{score.candidate}: hard_fail reasons cannot be blank.")
    return grounded


def code_hard_fails(caption: str, ctx: Context) -> list[tuple[str, str]]:
    """Pair each deterministic veto with the edit that resolves it."""
    text = comparison_copy(caption).replace("-", " ")
    vetoes = [
        (f"banned item: {item}", f'remove banned phrase "{item}"')
        for item in strings(ctx.get("s5.vocab.banned"))
        if banned_items({"caption": text}, [comparison_copy(item).replace("-", " ")])
    ]
    for limits in records(ctx.get("s5.length.per_channel")):
        if limits.get("platform") != ctx.inp.selection.platform:
            continue
        lower, upper = limits.get("min_chars"), limits.get("max_chars")
        if type(lower) is int and len(caption) < lower:
            vetoes.append(("length outside range", f"expand to at least {lower} characters"))
            break
        if type(upper) is int and len(caption) > upper:
            vetoes.append(("length outside range", f"shorten to at most {upper} characters"))
            break
    return vetoes
