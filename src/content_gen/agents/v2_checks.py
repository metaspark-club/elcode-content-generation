"""Doc 12 V2: validate the model's ranking and enforce photo safety before use."""

from collections.abc import Iterable, Mapping, Set
from typing import Literal

from content_gen.contracts.generated.internal.v2_asset_selector_output_schema import (
    RankedItem,
    V2AssetSelectorModelOutput,
)
from content_gen.prompts.blocks.core import mapping, records, strings


def selected_photos_in_scope(snapshot: Mapping[str, object], selected_ids: Iterable[str]) -> bool:
    candidates = mapping(snapshot.get("retrieval_candidates"))
    photos = {row["asset_id"] for row in records(candidates.get("photos"))}
    return set(selected_ids) <= photos


def ranking_errors(
    out: V2AssetSelectorModelOutput, photo_ids: Set[str], logo_ids: Set[str]
) -> list[str]:
    """Check completeness, brand scope and contract limits without echoing model text."""
    ranked_ids = {item.id for item in out.ranked}
    errors: list[str] = []
    if ranked_ids - photo_ids:
        errors.append("unknown id: rank only photo candidate ids")
    if len(ranked_ids) != len(out.ranked):
        errors.append("duplicate: rank each photo id only once")
    if photo_ids - ranked_ids:
        errors.append("missing: include every photo candidate")
    if sum(item.use == "hero" for item in out.ranked) > 1:
        errors.append("hero count: choose at most one hero")
    if any(not 1 <= len(item.reason.split()) <= 15 for item in out.ranked):
        errors.append("reason length: use 1 to 15 words for each reason")
    if out.logo_choice not in logo_ids:
        errors.append("logo: choose a logo candidate id")
    return errors


def hard_reject(photo: Mapping[str, object]) -> str | None:
    """Return the first mandatory rejection reason, independent of the model."""
    flags = {
        flag.casefold().replace("-", "_").replace(" ", "_") for flag in strings(photo.get("flags"))
    }
    consent = photo.get("people_consent") == "yes"
    if flags & {"consent_needed", "consent_missing"}:
        return "Consent is not recorded."
    if not consent and flags & {"minors_possible", "minor", "minors"}:
        return "Possible minors without recorded consent."
    if flags & {"low_quality", "poor_quality", "blurry"}:
        return "Image quality is too low."
    if not consent and "people" in flags:
        return "People without recorded consent."
    return None


def cutout_photo(snapshot: Mapping[str, object], asset_id: object) -> Mapping[str, object] | None:
    photos = records(mapping(snapshot.get("retrieval_candidates")).get("photos"))
    return next(
        (
            photo
            for photo in photos
            if photo["asset_id"] == asset_id
            and photo.get("kind") == "photo"
            and photo.get("brand_id") == snapshot["brand_id"]
        ),
        None,
    )


def cutout_photo_rejection(photo: Mapping[str, object] | None) -> str | None:
    if photo is None:
        return "photo_out_of_scope"
    if reason := hard_reject(photo):
        return reason
    if photo.get("people_consent") not in ("yes", "not_applicable"):
        return "consent_required"
    return None


def _order(item: RankedItem) -> tuple[int, float]:
    if item.use == "hero":
        return (0, 0)
    if item.use in ("supporting", "cutout"):
        return (1, -item.fit)
    return (2, 0)


def finalize(
    out: V2AssetSelectorModelOutput,
    photos: Mapping[str, Mapping[str, object]],
    *,
    background_mode: Literal["generate", "asset", "solid"],
    selected_asset_ids: tuple[str, ...],
) -> tuple[dict[str, object], tuple[str, ...]]:
    """Apply mandatory rejections and user preference to a semantically valid ranking."""
    ranked: list[RankedItem] = []
    warnings: list[str] = []
    for item in out.ranked:
        reason = hard_reject(photos[item.id])
        if reason is not None:
            if item.use != "reject":
                warnings.append(f"{item.id}: {reason}")
            item = item.model_copy(update={"use": "reject", "reason": reason, "fit": 0})
        ranked.append(item)

    hero = next((item for item in ranked if item.use == "hero"), None)
    if hero is None and background_mode == "asset":
        hero = max(
            (item for item in ranked if item.use == "supporting"),
            key=lambda item: item.fit,
            default=None,
        )
    if selected_asset_ids:
        selected = next((item for item in ranked if item.id == selected_asset_ids[0]), None)
        if selected is not None:
            if selected.use == "reject":
                warnings.append(f"{selected.id} cannot be used: {selected.reason}")
            else:
                hero = selected

    final = [
        item.model_copy(update={"use": "hero"})
        if item is hero
        else item.model_copy(update={"use": "supporting"})
        if item.use == "hero"
        else item
        for item in ranked
    ]
    final.sort(key=_order)
    return {"ranked": [item.model_dump() for item in final], "logo_choice": out.logo_choice}, tuple(
        warnings
    )
