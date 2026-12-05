"""C3: write one caption per C1 angle using only the rendered evidence."""

import asyncio
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from content_gen.agents.c3_checks import (
    caption_errors,
    drop_invalid_citations,
    map_captions,
    safe_caption_error,
)
from content_gen.agents.c4_checks import BriefPrice
from content_gen.agents.caption_types import CaptionCandidate, CaptionSet
from content_gen.contracts.boundary import ContractViolation, validate_payload
from content_gen.contracts.generated.internal.c3_copywriter_angle_output_schema import (
    C3ExperimentalSingleAngleModelOutput,
)
from content_gen.contracts.generated.internal.c3_copywriter_output_schema import (
    C3CopywriterModelOutput,
)
from content_gen.contracts.generated.operations.generate_captions_result_schema import (
    Brief,
    EvidenceSelection,
)
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import Context, Rendered, mapping, records, strings
from content_gen.prompts.blocks.prices import render_prices
from content_gen.prompts.registry import PromptRegistry, PromptVersion
from content_gen.prompts.structured import call_structured
from content_gen.prompts.untrusted import neutralize, wrap_untrusted
from content_gen.prompts.views import (
    DEFAULT_CAPS,
    ApproxTokenizer,
    CompiledContext,
    ContextBudgetError,
    compile_context,
)

_MODEL_SCHEMA = C3CopywriterModelOutput.model_json_schema()
_ANGLE_SCHEMA = C3ExperimentalSingleAngleModelOutput.model_json_schema()
FIRST_DRAFT_PROMPT_REF = "caption.copywriter@1.6.0"


class _Evidence(BaseModel):
    """Accept the C2Result dataclass or its serialized form at the boundary."""

    model_config = ConfigDict(from_attributes=True)
    selection: EvidenceSelection
    fact_ids: tuple[str, ...]
    passage_ids: tuple[str, ...]
    asset_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class C3Result:
    """Captions use real fact IDs; fact_aliases maps rendered options to those IDs."""

    captions: CaptionSet
    warnings: tuple[str, ...]
    needs_input: tuple[str, ...]
    attempts: int
    fact_aliases: Mapping[str, str]


def _options(block: Rendered) -> dict[str, str]:
    return {alias: block.aliases[alias] for alias in block.selectable_aliases}


def _canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _blocked(ctx: Context, text: str) -> bool:
    normalized = _canonical(text)
    return ctx.blocked_text(text) or any(
        _canonical(str(fact["statement"])) in normalized for fact in ctx.withheld
    )


def _brief(
    plan: Brief, ctx: Context, displays: Mapping[str, str]
) -> tuple[str, dict[str, set[str]]]:
    def filtered(text: str) -> str:
        return "" if _blocked(ctx, text) else text

    def option(real: str, prefix: str) -> str:
        alias = displays.get(real)
        if not alias or not alias.startswith(prefix):
            raise ValueError(f"Brief references an unavailable {prefix} option")
        return alias

    angles = []
    allowed = {}
    for angle in plan.angles:
        facts = [
            displays[f.root]
            for f in angle.allowed_fact_ids
            if f.root in ctx.public_ids and f.root in displays
        ]
        allowed[angle.id] = set(facts)
        angles.append(
            {
                "id": filtered(angle.id),
                "name": filtered(angle.name),
                "hook_style": filtered(angle.hook_style),
                "emotional_lever": filtered(angle.emotional_lever),
                "approach": filtered(angle.approach),
                "allowed_fact_ids": facts,
                "must_avoid": [s.root for s in angle.must_avoid if not _blocked(ctx, s.root)],
            }
        )
    projection = {
        "central_message": filtered(plan.central_message),
        "segment_id": filtered(plan.segment_id),
        "pillar_id": filtered(plan.pillar_id),
        "objective_id": filtered(plan.objective_id),
        "message_id": option(plan.message_id, "M"),
        "cta_id": option(plan.cta_id.root, "CTA") if plan.cta_id else None,
        "angles": angles,
    }
    return wrap_untrusted("note", json.dumps(projection, ensure_ascii=False)), allowed


# Critic fix lines may quote caption prose. Keep quote delimiters in the data;
# an unterminated quotation consumes the remainder instead of promoting it to a fix.
_QUOTED = re.compile(
    r"""(
          "(?:\\.|[^"\\])*(?:"|\\?\Z)  # allow escaped double quotes
        | “[^”]*(?:”|\Z)
        | \u2018.*?(?:\u2019(?!\w)|\Z)
        | (?<!\w)'.*?(?:'(?!\w)|\Z)     # ignore apostrophes inside words
        | `[^`]*(?:`|\Z)
        | ^[ \t]*>[^\n]*                 # a blockquote line
    )""",
    re.DOTALL | re.MULTILINE | re.VERBOSE,
)


def _revision(
    ctx: Context, instruction: str | None, previous: Sequence[CaptionCandidate] | None
) -> str:
    block = ""
    if instruction:
        # C4 supplies a complete section, whereas C5/C6 can supply bare fix lines.
        start, end = "<revision_instructions>", "</revision_instructions>"
        text = instruction.strip()
        if text.startswith(start) and text.endswith(end):
            text = text[len(start) : -len(end)].strip()
        text = "\n".join(line for line in text.splitlines() if not _blocked(ctx, line))
        body = "".join(
            wrap_untrusted("note", part) if index % 2 else neutralize(part)
            for index, part in enumerate(_QUOTED.split(text))
        )
        block = f"{start}\n{body}\n{end}\n"
    if previous is not None:
        previews = [
            wrap_untrusted(
                "note",
                "\n".join(
                    text
                    for text in (c.hook, c.caption.partition("\n")[0])
                    if not _blocked(ctx, text)
                ),
            )
            for c in previous
        ]
        block += "<previous_candidates>\n" + "\n".join(previews) + "\n</previous_candidates>\n"
    return block


async def write_captions(
    brief: Mapping[str, object],
    evidence: object,
    snapshot: Mapping[str, object],
    *,
    platform: str,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
    revision_instructions: str | None = None,
    previous: Sequence[CaptionCandidate] | CaptionSet | None = None,
    draft_to_revise: Sequence[CaptionCandidate] | None = None,
    user_request: str | None = None,
    prices: Sequence[BriefPrice] = (),
    independent_angles: bool = False,
) -> C3Result:
    if independent_angles and (
        revision_instructions is not None or previous is not None or draft_to_revise is not None
    ):
        raise ValueError("The independent-angle experiment only evaluates first drafts")
    plan = Brief.model_validate(brief)
    picks = _Evidence.model_validate(evidence)
    fact_ids = [f.root for a in plan.angles for f in a.allowed_fact_ids]
    # Rank message dependencies first so narrowing the ledger preserves the
    # selected positioning row. Only _brief builds an angle's citation scope.
    message_proof = [
        fact_id
        for message in records(mapping(snapshot.get("fields")).get("s4.key_messages"))
        if message.get("id") == plan.message_id
        for fact_id in strings(message.get("linked_proof"))
    ]
    inp = RenderInput(
        snapshot,
        Selection(
            segment_id=plan.segment_id,
            pillar_id=plan.pillar_id,
            platform=platform,
            brief=user_request or "",
            fact_ids=tuple(dict.fromkeys((*message_proof, *picks.fact_ids, *fact_ids))),
            passage_ids=picks.passage_ids,
        ),
        canonical_strategy_ids=True,
    )
    ctx = Context(inp)
    if not any(row.get("id") == plan.objective_id for row in records(ctx.get("s4.objectives"))):
        raise ValueError("Unknown objective_id in snapshot")
    prompt = prompts.resolve(
        "caption.copywriter@1.2.0" if draft_to_revise is not None else FIRST_DRAFT_PROMPT_REF
    )
    # Preserve existing direct C3 callers that pass a complete draft.
    prior_candidates = previous.candidates if isinstance(previous, CaptionSet) else previous
    revision = _revision(ctx, revision_instructions, prior_candidates)
    draft_rows = [
        wrap_untrusted("document", candidate.caption, attrs={"id": candidate.angle_id})
        for candidate in draft_to_revise or ()
        if not _blocked(ctx, candidate.caption)
    ]
    draft = (
        "<draft_to_revise>\n" + "\n".join(draft_rows) + "\n</draft_to_revise>\n"
        if draft_rows
        else ""
    )
    assets = {
        str(item["asset_id"])
        for group in ("photos", "logos")
        for item in records(ctx.get(f"retrieval_candidates.{group}"))
    }
    if not assets.issuperset(picks.asset_ids):
        raise ValueError("Unknown asset_ids in snapshot")
    other_ids = set(picks.passage_ids) | set(picks.asset_ids)
    price_block = render_prices(prices, ctx)

    def task(
        displays: Mapping[str, str], version: PromptVersion, angle: str | None = None
    ) -> tuple[str, dict[str, set[str]]]:
        projection, allowed = _brief(plan, ctx, displays)
        lines = []
        for pick in picks.selection.selected:
            if pick.id in picks.fact_ids and pick.id in ctx.public_ids and pick.id in displays:
                display = displays[pick.id]
            elif pick.id in other_ids and not _blocked(ctx, pick.id):
                display = neutralize(pick.id)
            else:
                continue
            reason = "" if _blocked(ctx, pick.reason) else pick.reason
            lines.append(f"{display} | {pick.role} | {wrap_untrusted('note', reason)}")
        return version.user_template.rstrip().removesuffix("\nReturn JSON only.").format(
            brief=projection,
            brief_prices=price_block,
            selected_evidence="\n".join(lines),
            revision_block=revision + draft,
            angle_id=angle,
        ), allowed

    # Budget the maximal projection. Rendering can remove options, so rebuild the
    # (never larger) task and citation allowlists from actual option rows only.
    def compile_draft() -> CompiledContext:
        maximal_task, _ = task(ctx.allocations, prompt)
        return compile_context(
            "C3",
            inp,
            system_text=prompt.system_text,
            task=maximal_task,
            output_schema=_MODEL_SCHEMA,
        )

    try:
        context = compile_draft()
    except ContextBudgetError:
        if not draft:
            raise
        # Keep correction instructions and the original context on oversized drafts.
        draft = ""
        context = compile_draft()
    blocks = {**context.blocks, "user_request": context.user_request}
    facts, positioning = _options(blocks["fact_ledger"]), _options(blocks["positioning"])
    ctas = {key: value for key, value in positioning.items() if key.startswith("CTA")}
    displays = {real: alias for alias, real in (facts | positioning).items()}
    final_task, allowed = task(displays, prompt)

    def validate(value: dict[str, object], version: PromptVersion, angle: str | None) -> list[str]:
        # The generated standalone schema guides decoding; the vendored schema
        # retains constraints (e.g. uniqueItems) not represented by the model.
        try:
            validate_payload(f"schemas/{version.output_schema}", value)
        except ContractViolation as exc:
            return [f"{path}: {message}" for path, message in exc.errors]
        drop_invalid_citations(value, allowed)
        return caption_errors(value, allowed, ctas, no_cta=plan.cta_id is None, only_angle=angle)

    async def generate(
        version: PromptVersion, schema: Mapping[str, object], angle: str | None = None
    ) -> tuple[dict[str, object], int]:
        rendered_task = final_task if angle is None else task(displays, version, angle)[0]
        messages = assemble(PromptParts(version, blocks, rendered_task, schema))
        if angle is not None:
            tokenizer = ApproxTokenizer()
            if (
                sum(tokenizer.count(message.content) for message in messages)
                > DEFAULT_CAPS["total"]
            ):
                raise ContextBudgetError("Independent-angle context exceeds the C3 budget")
        call = models.resolve_call(version)
        result = await call_structured(
            model,
            call,
            messages,
            schema,
            guided=models.endpoint(call.model_alias).supports_guided_json,
            semantic=lambda value: validate(value, version, angle),
            safe_semantic_error=safe_caption_error,
        )
        return result.value, result.attempts

    if independent_angles:
        version = prompts.resolve("caption.copywriter.angle@1.0.0")
        replies = await asyncio.gather(
            *(generate(version, _ANGLE_SCHEMA, angle) for angle in allowed),
            return_exceptions=True,
        )
        attempts = 0
        candidates: list[object] = []
        warnings: list[str] = []
        needs_input: list[str] = []
        for reply in replies:
            if isinstance(reply, BaseException):
                raise reply
            value, count = reply
            candidates.extend(records(value["candidates"]))
            warnings.extend(strings(value["warnings"]))
            needs_input.extend(strings(value["needs_input"]))
            attempts += count
        merged: dict[str, object] = {
            "candidates": candidates,
            "warnings": list(dict.fromkeys(warnings)),
            "needs_input": list(dict.fromkeys(needs_input)),
        }
        if validate(merged, prompt, None):
            raise ValueError("Independent-angle replies failed combined caption validation")
    else:
        merged, attempts = await generate(prompt, _MODEL_SCHEMA)
    captions = map_captions(merged, facts, ctas, allowed)
    return C3Result(captions, captions.warnings, captions.needs_input, attempts, facts)
