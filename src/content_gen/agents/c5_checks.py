"""Ground C5 rubric evidence and enforce the deterministic voice vetoes (#62)."""

from collections.abc import Mapping
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from content_gen.agents.c4_checks import comparison_copy
from content_gen.contracts.boundary import ContractViolation, contract_registry, validate_payload
from content_gen.contracts.generated.operations.generate_captions_result_schema import VoiceScore
from content_gen.prompts.blocks.core import Context, mapping, records, strings
from content_gen.prompts.semantic import banned_items

EVIDENCE_QUOTE_ERROR = (
    "Every score dimension must quote exact words from its own candidate caption."
)


class VoiceCritique(BaseModel):
    """Typed access to the contract-validated model response."""

    model_config = ConfigDict(extra="forbid")
    scores: Annotated[list[VoiceScore], Field(min_length=1, max_length=3)]


def voice_score_schema() -> dict[str, object]:
    """Use the wire contract for decoding, including optional, non-null tone deltas."""
    internal = (
        contract_registry()
        .resolver(
            "https://elcode.dev/contracts/content/0.1.0/internal/c5_voice_critic.output.schema.json"
        )
        .lookup("")
    )
    schema = {key: value for key, value in mapping(internal.contents).items() if key != "$id"}
    scores = mapping(mapping(schema["properties"])["scores"])
    voice_score = internal.resolver.lookup(str(mapping(scores["items"])["$ref"]))
    score = mapping(voice_score.contents)
    fields = mapping(score["properties"])
    candidate = voice_score.resolver.lookup(str(mapping(fields["candidate"])["$ref"]))
    item = {**score, "properties": {**fields, "candidate": candidate.contents}}
    return {**schema, "properties": {"scores": {**scores, "items": item}}}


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
    invalid_evidence = False
    dials = mapping(ctx.get("s5.tone.dials"))
    for score in scores:
        angle = score.candidate
        caption = " ".join(captions[angle].split())
        for name, dimension in score.dimensions.model_dump().items():
            if " ".join(dimension["evidence"].split()) not in caption:
                invalid_evidence = True
                errors.append(f"{angle}: {name} evidence must quote this caption verbatim.")
        if score.dimensions.tone_dials.off_by.model_fields_set - dials.keys():
            errors.append(f"{angle}: off_by names a dial without a brand target.")
        if any(not reason.root.strip() for reason in score.hard_fail):
            errors.append(f"{angle}: hard_fail reasons cannot be blank.")
    if invalid_evidence:
        errors.append(EVIDENCE_QUOTE_ERROR)
    return errors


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
