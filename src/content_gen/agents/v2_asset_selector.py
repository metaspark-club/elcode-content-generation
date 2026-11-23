"""V2: rank this brand's retrieved photos and choose a logo for the post."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from jsonschema import Draft202012Validator

from content_gen.agents.v2_checks import finalize, ranking_errors
from content_gen.contracts.boundary import contract_registry
from content_gen.contracts.generated.internal.v2_asset_selector_output_schema import (
    V2AssetSelectorModelOutput as V2ModelOutput,
)
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import mapping, records, strings
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import StructuredOutputError, call_structured
from content_gen.prompts.untrusted import wrap_untrusted
from content_gen.prompts.views import compile_context

_SCHEMA = V2ModelOutput.model_json_schema()
_OUTPUT_REF = (
    "https://elcode.dev/contracts/content/0.1.0/operations/"
    "generate_visual_draft.result.schema.json#/$defs/v2_asset_selection"
)


@dataclass(frozen=True)
class AssetSelectionInput:
    caption: str
    art_direction: Mapping[str, object]
    pillar_id: str | None
    background_mode: Literal["generate", "asset", "solid"]
    selected_asset_ids: tuple[str, ...]
    language: str


@dataclass(frozen=True)
class V2Result:
    output: dict[str, object]
    hero_asset_id: str | None
    warnings: tuple[str, ...]
    attempts: int


class V2Error(Exception):
    def __init__(
        self,
        code: Literal["unsupported_language", "invalid_output", "needs_input", "invalid_request"],
        message: str,
    ) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _default_logo(snapshot: Mapping[str, object], logo_ids: Sequence[str]) -> str:
    fields = mapping(snapshot.get("fields"))
    for logo in records(fields.get("s6.logos")):
        asset_id = logo.get("asset_id")
        if logo.get("variant") == "primary" and isinstance(asset_id, str) and asset_id in logo_ids:
            return asset_id
    return logo_ids[0]


def _brief(inp: AssetSelectionInput) -> str:
    background = mapping(inp.art_direction["background"])
    scrim = mapping(inp.art_direction["scrim"])
    layout = mapping(inp.art_direction["layout_intent"])
    cutout = mapping(inp.art_direction.get("cutout"))
    return "\n".join(
        (
            f"Caption: {inp.caption}",
            f"Composition: {background['composition_note']}",
            f"Palette: {', '.join(strings(background['palette']))}",
            f"Scrim needed: {'yes' if scrim['needed'] else 'no'}",
            f"Logo zone: {layout['logo_zone']}",
            f"Cut-out photo: {cutout.get('asset_id') if cutout.get('needed') else 'none'}",
        )
    )


def _result(output: dict[str, object], warnings: tuple[str, ...], attempts: int) -> V2Result:
    Draft202012Validator({"$ref": _OUTPUT_REF}, registry=contract_registry()).validate(output)
    hero_asset_id = next(
        (str(item["id"]) for item in records(output["ranked"]) if item["use"] == "hero"), None
    )
    return V2Result(output, hero_asset_id, warnings, attempts)


async def select_assets(
    inp: AssetSelectionInput,
    snapshot: Mapping[str, object],
    *,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
) -> V2Result:
    if inp.language != "en":
        raise V2Error("unsupported_language", "Asset selection requires an English caption.")
    candidates = mapping(snapshot.get("retrieval_candidates"))
    photos = {str(photo["asset_id"]): photo for photo in records(candidates.get("photos"))}
    logo_ids = tuple(str(logo["asset_id"]) for logo in records(candidates.get("logos")))
    if not logo_ids:
        raise V2Error("needs_input", "s6.logos")
    if any(asset_id not in photos for asset_id in inp.selected_asset_ids):
        raise V2Error(
            "invalid_request", "Selected assets must be photo candidates in the snapshot."
        )
    if not photos:
        warnings: tuple[str, ...] = (
            ("No approved photos are available; use a generated background.",)
            if inp.background_mode == "asset"
            else ()
        )
        return _result(
            {"ranked": [], "logo_choice": _default_logo(snapshot, logo_ids)}, warnings, 0
        )

    prompt = prompts.latest("visual.asset_selector")
    task = (
        prompt.user_template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(
            brief=wrap_untrusted("document", _brief(inp)),
            background_mode=inp.background_mode,
            selected=", ".join(inp.selected_asset_ids) or "none",
        )
    )
    context = compile_context(
        "V2",
        RenderInput(snapshot, Selection(pillar_id=inp.pillar_id)),
        system_text=prompt.system_text,
        task=task,
        output_schema=_SCHEMA,
    )
    logo_id_set = frozenset(logo_ids)

    def check(value: dict[str, object]) -> list[str]:
        return ranking_errors(V2ModelOutput.model_validate(value), photos.keys(), logo_id_set)

    call = models.resolve_call(prompt)
    try:
        result = await call_structured(
            model,
            call,
            assemble(PromptParts(prompt, context.blocks, task, _SCHEMA)),
            _SCHEMA,
            guided=models.endpoint(call.model_alias).supports_guided_json,
            semantic=check,
        )
    except StructuredOutputError as exc:
        raise V2Error("invalid_output", "; ".join(exc.errors)) from exc
    output, warnings = finalize(
        V2ModelOutput.model_validate(result.value),
        photos,
        background_mode=inp.background_mode,
        selected_asset_ids=inp.selected_asset_ids,
    )
    return _result(output, warnings, result.attempts)
