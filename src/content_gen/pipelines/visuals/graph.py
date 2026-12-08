"""V0-V4 inside one visual draft operation (#78)."""

from collections.abc import Mapping
from dataclasses import replace
from itertools import pairwise
from typing import TypedDict, cast

from langgraph.graph import END, START, StateGraph

from content_gen.agents.v0_poster_copy import PosterCopyInput, V0Result, plan_poster_copy
from content_gen.agents.v1_art_director import ArtDirectionInput, ExistingCutout, V1Result
from content_gen.agents.v2_asset_selector import AssetSelectionInput, V2Result, select_assets
from content_gen.agents.v2_checks import selected_photos_in_scope
from content_gen.agents.v4_alt_text import AltTextInput, write_alt_text
from content_gen.contracts.generated.internal.poster_template_schema import PosterTemplate
from content_gen.operations.concurrency import gather_ordered
from content_gen.ports.image import ImageOutput
from content_gen.prompts.blocks.core import eligible, mapping, records, strings

from .background import BackgroundResult, art_direction, choose_background, generate_previews
from .composer import ComposeInput, compose
from .image_jobs import asset_receipt
from .qa import QaFixResult, auto_fix
from .state import VisualDraftRequest, VisualInputError, VisualOutputError, VisualResult, VisualRun
from .subject import CutoutResult, has_available_cutout, prepare_cutout
from .templates import TemplateNotFound, default_catalogue, supports_background_mode

DRAFT_STAGES = (
    "poster_copy_planner",
    "art_director",
    "asset_selector",
    "subject_cutout",
    "image_generation",
    "vision_critic",
    "compose",
    "qa",
    "alt_text_writer",
)


class _State(TypedDict, total=False):
    poster: V0Result
    direction_input: ArtDirectionInput
    direction: V1Result
    assets: V2Result
    cutout: CutoutResult
    initial_previews: tuple[ImageOutput, ...]
    background: BackgroundResult
    document: dict[str, object]
    compose_warnings: tuple[str, ...]
    qa: QaFixResult
    result: VisualResult


def _template(request: VisualDraftRequest, *, cutout_available: bool = False) -> PosterTemplate:
    catalogue = default_catalogue()
    mode = request.background_mode
    if request.template_preference is not None:
        try:
            template = catalogue.get(request.template_preference)
        except TemplateNotFound as exc:
            raise VisualInputError("Unknown template preference") from exc
        if not supports_background_mode(template, mode):
            raise VisualInputError("Template does not support the requested background mode")
        return template
    supported = [t for t in catalogue.templates.values() if supports_background_mode(t, mode)]
    if not supported:
        raise VisualInputError("No template supports the requested background mode")
    cutout = next((t for t in supported if t.cutout_slot is not None), None)
    if cutout_available and cutout is not None:
        return cutout
    return next((t for t in supported if t.preferred_background_mode == mode), supported[0])


def draft_scope_violation(
    request: VisualDraftRequest, snapshot: Mapping[str, object]
) -> tuple[str, str] | None:
    fields = mapping(snapshot.get("fields"))
    for path, identifier, source in (
        ("$.brief.pillar_id", request.brief["pillar_id"], "s7.pillars"),
        ("$.brief.segment_id", request.brief["segment_id"], "s3.segments"),
        ("$.brief.objective_id", request.brief["objective_id"], "s4.objectives"),
        ("$.brief.message_id", request.brief["message_id"], "s4.key_messages"),
        ("$.brief.cta_id", request.brief["cta_id"], "s4.ctas"),
        ("$.campaign_id", request.campaign_id, "s7.campaigns"),
    ):
        if identifier is not None and not any(
            row.get("id") == identifier for row in records(fields.get(source))
        ):
            return path, f"Selection is outside the snapshot scope for {source}"
    ledger = records(snapshot.get("fact_ledger"))
    public_facts = {row["fact_id"] for row in ledger if eligible(row)}
    brief_facts = {
        fact
        for angle in records(request.brief.get("angles"))
        for fact in strings(angle.get("allowed_fact_ids"))
    }
    if not set(request.fact_ids) <= public_facts:
        return (
            "$.approved_caption.claims_used",
            "Caption cites a fact outside the public snapshot ledger",
        )
    if not brief_facts <= public_facts:
        return "$.brief.angles", "Brief cites a fact outside the public snapshot ledger"
    if not selected_photos_in_scope(snapshot, request.selected_asset_ids):
        return "$.selected_asset_ids", "Selected assets must be photo candidates in the snapshot"
    return None


class _VisualDraft:
    def __init__(
        self, request: VisualDraftRequest, run: VisualRun, template: PosterTemplate
    ) -> None:
        self.request = request
        self.run = run
        self.template = template

    async def poster_copy(self, state: _State) -> _State:
        await self.run.stage("poster_copy_planner")
        req, deps = self.request, self.run.deps
        result = await self.run.model_call(
            "poster_copy_planner",
            lambda model: plan_poster_copy(
                PosterCopyInput(req.caption, req.fact_ids, self.template, req.language),
                self.run.snapshot,
                model=model,
                prompts=deps.prompts,
                models=deps.models,
            ),
        )
        return {"poster": result}

    async def direct(self, state: _State) -> _State:
        req = self.request
        inp = ArtDirectionInput(
            req.caption,
            state["poster"].output,
            cast(str, req.brief["pillar_id"]),
            req.campaign_id,
            req.background_mode,
            self.template.template_id,
            None,
            req.language,
        )
        return {"direction_input": inp, "direction": await art_direction(self.run, inp)}

    async def _prepare_assets(self, state: _State) -> _State:
        req, deps = self.request, self.run.deps
        inp = AssetSelectionInput(
            req.caption,
            state["direction"].output,
            cast(str, req.brief["pillar_id"]),
            req.background_mode,
            req.selected_asset_ids,
            req.language,
        )
        result = await self.run.model_call(
            "asset_selector",
            lambda model: select_assets(
                inp, self.run.snapshot, model=model, prompts=deps.prompts, models=deps.models
            ),
        )
        direction = state["direction"]
        if mapping(direction.output["cutout"])["needed"]:
            return {"assets": result, "cutout": await prepare_cutout(self.run, direction, result)}
        return {"assets": result}

    async def prepare(self, state: _State) -> _State:
        await self.run.stage("asset_selector")
        if self.request.background_mode != "generate":
            return await self._prepare_assets(state)

        async def previews() -> _State:
            return {"initial_previews": await generate_previews(self.run, state["direction"], 0)}

        # The preview request uses only V1's plan. Asset selection and the cut-out
        # still settle before QA and any V1 retry with existing-cutout feedback.
        assets, initial = await gather_ordered(self._prepare_assets(state), previews())
        return {**assets, **initial}

    async def background(self, state: _State) -> _State:
        inp, direction = state["direction_input"], state["direction"]
        cutout = state.get("cutout")
        if cutout and cutout.warning:
            direction = replace(
                direction,
                output={
                    **direction.output,
                    "cutout": {
                        "needed": False,
                        "asset_id": None,
                        "reason": cutout.warning.partition(":")[2] or cutout.warning,
                    },
                },
            )
        hero = state["assets"].hero_asset_id
        if cutout and cutout.layer and (slot := direction.template.cutout_slot) is not None:
            inp = replace(inp, existing_cutout=ExistingCutout(slot.bbox, cutout.layer.alt))
            if hero == cutout.layer.asset_id:
                hero = None
        result = await choose_background(
            self.run, inp, direction, hero, initial_previews=state.get("initial_previews")
        )
        return {"background": result}

    async def compose(self, state: _State) -> _State:
        await self.run.stage("compose")
        bg = state["background"]
        if bg.choice is None:
            raise VisualOutputError("Visual draft is missing its background choice")
        result = compose(
            ComposeInput(
                self.request.post_id,
                1,
                self.template,
                state["poster"].output,
                bg.direction.output,
                state["assets"].output,
                bg.choice,
                self.request.language,
                state.get("cutout", CutoutResult()).layer,
            ),
            self.run.snapshot,
            metrics=self.run.deps.metrics,
        )
        return {"document": result.document, "compose_warnings": result.warnings}

    async def qa(self, state: _State) -> _State:
        await self.run.stage("qa")
        doc = state["document"]
        background = state["background"]
        images = await background.image_bytes(self.run)
        await self.run.checkpoint()
        return {
            "qa": auto_fix(
                doc,
                self.template,
                self.run.snapshot,
                metrics=self.run.deps.metrics,
                image_tones=background.image_tones(doc),
                image_bytes=images,
            )
        }

    async def alt_text(self, state: _State) -> _State:
        await self.run.stage("alt_text_writer")
        deps = self.run.deps
        poster, bg, fixed = state["poster"], state["background"], state["qa"]
        direction = bg.direction.output
        inp = AltTextInput(
            poster.output, direction, fixed.document, bg.vision_image, self.request.language
        )
        alt = await self.run.vision_call(
            "alt_text_writer",
            lambda vision: write_alt_text(
                inp, self.run.snapshot, vision=vision, prompts=deps.prompts, models=deps.models
            ),
            valid=lambda result: not result.fallback_used,
        )
        await self.run.checkpoint()
        cutout = state.get("cutout", CutoutResult())
        assets = bg.assets_for(fixed.document)
        if cutout.mask is not None:
            assets.append(asset_receipt(cutout.mask))
        return {
            "result": VisualResult(
                output={
                    "poster_copy": poster.output,
                    "rationale": direction["rationale"],
                    "design_document": fixed.document,
                    "vision_scores": bg.vision_scores,
                    "alt_text": alt.alt_text,
                    "background_fallback_used": bg.fallback_used,
                    "background_candidates": bg.candidates,
                    "generated_assets": assets,
                },
                warnings=(
                    *strings(direction["warnings"]),
                    *state["assets"].warnings,
                    *((cutout.warning,) if cutout.warning else ()),
                    *bg.warnings,
                    *state["compose_warnings"],
                    *fixed.warnings,
                    *alt.warnings,
                ),
                needs_input=tuple(strings(direction["needs_input"])),
                injection_suspected=poster.injection_suspected or bg.direction.injection_suspected,
            )
        }


async def run_visual_draft(request: VisualDraftRequest, run: VisualRun) -> VisualResult:
    if violation := draft_scope_violation(request, run.snapshot):
        raise VisualInputError(violation[1])
    cutout_available = (
        request.template_preference is None
        and request.background_mode == "generate"
        and await has_available_cutout(run)
    )
    template = _template(request, cutout_available=cutout_available)
    nodes = _VisualDraft(request, run, template)
    graph: StateGraph[_State, None, _State, _State] = StateGraph(_State)
    graph.add_node("poster_copy_planner", nodes.poster_copy)
    graph.add_node("art_director", nodes.direct)
    graph.add_node("asset_selector", nodes.prepare)
    graph.add_node("background", nodes.background)
    graph.add_node("compose", nodes.compose)
    graph.add_node("qa", nodes.qa)
    graph.add_node("alt_text_writer", nodes.alt_text)
    path = (
        START,
        "poster_copy_planner",
        "art_director",
        "asset_selector",
        "background",
        "compose",
        "qa",
        "alt_text_writer",
        END,
    )
    for start, end in pairwise(path):
        graph.add_edge(start, end)
    final = await graph.compile().ainvoke({})
    return cast(VisualResult, final["result"])
