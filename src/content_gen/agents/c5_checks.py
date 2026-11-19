"""Ground C5 rubric evidence and enforce the deterministic voice vetoes (#62)."""

from collections.abc import Mapping
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from content_gen.contracts.boundary import ContractViolation, validate_payload
from content_gen.contracts.generated.operations.generate_captions_result_schema import VoiceScore
from content_gen.prompts.blocks.core import Context, mapping, records, strings
from content_gen.prompts.semantic import banned_items


class VoiceCritique(BaseModel):
    """Self-contained schema for guided decoding; the vendored schema is authoritative."""

    model_config = ConfigDict(extra="forbid")
    scores: Annotated[list[VoiceScore], Field(min_length=1, max_length=3)]


def score_errors(
    value: dict[str, object], schema: str, captions: Mapping[str, str], ctx: Context
) -> list[str]:
    try:
        validate_payload(schema, value)
        scores = VoiceCritique.model_validate(value, strict=True).scores
    except (ContractViolation, ValidationError) as exc:
        return [str(exc)]
    if len(scores) != len(captions) or {s.candidate for s in scores} != captions.keys():
        return ["Return exactly one score per candidate angle."]
    errors: list[str] = []
    dials = mapping(ctx.get("s5.tone.dials"))
    for score in scores:
        angle = score.candidate
        caption = " ".join(captions[angle].split())
        for name, dimension in score.dimensions.model_dump().items():
            if " ".join(dimension["evidence"].split()) not in caption:
                errors.append(f"{angle}: {name} evidence must quote this caption verbatim.")
        if score.dimensions.tone_dials.off_by.model_fields_set - dials.keys():
            errors.append(f"{angle}: off_by names a dial without a brand target.")
        if any(not reason.root.strip() for reason in score.hard_fail):
            errors.append(f"{angle}: hard_fail reasons cannot be blank.")
    return errors


def code_hard_fails(caption: str, ctx: Context) -> list[str]:
    reasons = [
        f"banned item: {item}"
        for item in strings(ctx.get("s5.vocab.banned"))
        if banned_items({"caption": caption}, [item])
    ]
    for limits in records(ctx.get("s5.length.per_channel")):
        if limits.get("platform") != ctx.inp.selection.platform:
            continue
        lower, upper = limits.get("min_chars"), limits.get("max_chars")
        if (type(lower) is int and len(caption) < lower) or (
            type(upper) is int and len(caption) > upper
        ):
            reasons.append("length outside range")
            break
    return reasons
