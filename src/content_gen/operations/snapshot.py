"""Check an embedded snapshot's identity and scope its contents to the brand."""

import logging
from collections.abc import Mapping

from content_gen.prompts.blocks.core import mapping, records, sequence

logger = logging.getLogger(__name__)

_CANDIDATE_IDS = {
    "facts": "fact_id",
    "passages": "passage_id",
    "photos": "asset_id",
    "logos": "asset_id",
}


class SnapshotInputError(ValueError):
    """The submitted snapshot or its identity is invalid."""


def image_asset_conflicts(snapshot: Mapping[str, object], asset_id: object) -> bool:
    """Return whether a candidate in the original snapshot belongs to another brand."""
    foreign_ids = snapshot.get("_foreign_image_ids")
    return (
        isinstance(foreign_ids, frozenset) and isinstance(asset_id, str) and asset_id in foreign_ids
    )


def snapshot_provenance(snapshot: Mapping[str, object]) -> dict[str, object] | None:
    if not snapshot:
        return None
    return {
        "package_version": snapshot.get("package_version"),
        "content_hash": f"sha256:{snapshot.get('content_hash')}",
    }


def load_pinned_snapshot(
    request: Mapping[str, object], *, log_drops: bool = True
) -> Mapping[str, object]:
    snapshot = mapping(mapping(request.get("input")).get("snapshot"))
    if not snapshot or snapshot.get("brand_id") != request.get("brand_id"):
        raise SnapshotInputError("Snapshot brand does not match the request")
    if snapshot.get("snapshot_id") != request.get("snapshot_id"):
        raise SnapshotInputError("Snapshot ID does not match the request")
    exemplars = records(snapshot.get("exemplars"))
    if exemplars:
        positive = sum(row["polarity"] == "+" for row in exemplars)
        if not 2 <= positive <= 3 or len(exemplars) - positive > 1:
            raise SnapshotInputError(
                "Snapshot exemplars require two or three positive examples and at most one negative"
            )
    return _scope_snapshot(snapshot, request, log_drops=log_drops)


def _scope_snapshot(
    snapshot: Mapping[str, object], request: Mapping[str, object], *, log_drops: bool
) -> Mapping[str, object]:
    brand_id = snapshot["brand_id"]
    log_context = {
        "operation_id": request.get("operation_id"),
        "request_id": request.get("request_id"),
    }
    foreign_assets: dict[str, set[object]] = {"photo": set(), "logo": set()}

    def own_items(rows: object, kind: str, id_key: str) -> list[Mapping[str, object]]:
        kept: list[Mapping[str, object]] = []
        for row in records(rows):
            row_brand = row.get("brand_id")
            if row_brand is not None and row_brand == brand_id:
                kept.append(row)
                continue
            if log_drops:
                item_id = row.get(id_key)
                logger.warning(
                    "Dropped cross-brand snapshot %s %s",
                    kind,
                    item_id,
                    extra={**log_context, "item_kind": kind, "item_id": item_id},
                )
            if kind in foreign_assets:
                foreign_assets[kind].add(row[id_key])
        return kept

    scoped = dict(snapshot)
    scoped["fact_ledger"] = own_items(snapshot["fact_ledger"], "fact", "fact_id")
    scoped["learned_rules"] = [
        row
        for row in own_items(snapshot.get("learned_rules"), "learned rule", "rule_id")
        if row.get("status") == "active"
    ]
    retrieved = mapping(snapshot["retrieval_candidates"])
    candidates = {
        group: own_items(retrieved[group], group.removesuffix("s"), id_key)
        for group, id_key in _CANDIDATE_IDS.items()
    }
    scoped["retrieval_candidates"] = candidates
    # Preserve ownership conflicts for secondary image references after scoping.
    conflicts = foreign_assets["photo"] | foreign_assets["logo"]
    if conflicts:
        scoped["_foreign_image_ids"] = frozenset(conflicts)

    # The visual pipeline also uses these library fields as asset references.
    fields = dict(mapping(snapshot.get("fields")))
    foreign_photos = foreign_assets["photo"] - {row["asset_id"] for row in candidates["photos"]}
    foreign_logos = foreign_assets["logo"] - {row["asset_id"] for row in candidates["logos"]}
    if foreign_photos and "s6.photo_library" in fields:
        fields["s6.photo_library"] = [
            asset_id
            for asset_id in sequence(fields["s6.photo_library"])
            if asset_id not in foreign_photos
        ]
    if foreign_logos and "s6.logos" in fields:
        fields["s6.logos"] = [
            row for row in records(fields["s6.logos"]) if row["asset_id"] not in foreign_logos
        ]
    scoped["fields"] = fields
    return scoped
