"""Local structural inventory for a private golden brief set."""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from content_gen.evals.sets import EvalCase, is_seeded_or_synthetic, load_set
from content_gen.prompts.blocks.core import mapping, records

_PAIR_TARGET = 30


@dataclass(frozen=True)
class GoldenInventory:
    total_cases: int
    golden_tagged: int
    seeded_or_synthetic: int
    unclassified: int
    excluded_golden: int
    duplicate_golden_briefs: int
    eligible_golden_briefs: int
    additional_briefs_needed: int
    eligible_pillars: int
    snapshot_pillars: int
    snapshots_without_required_voice_anchors: int
    structurally_ready: bool


def inventory(cases: Sequence[EvalCase]) -> GoldenInventory:
    """Report aggregate coverage without interpreting tags as team approval."""
    briefs: set[str] = set()
    covered_pillars: set[str] = set()
    snapshot_pillars: set[str] = set()
    missing_anchor_snapshots: set[tuple[object, object]] = set()
    brands: set[object] = set()
    golden = seeded = excluded = duplicates = 0
    for case in cases:
        payload = case.payload()
        brands.add(payload.get("brand_id"))
        if is_seeded_or_synthetic(case):
            seeded += 1
            continue
        if "golden" not in case.tags:
            continue
        golden += 1
        data = mapping(payload.get("input"))
        snapshot = mapping(data.get("snapshot"))
        fields = mapping(snapshot.get("fields"))
        pillars = {str(row["id"]) for row in records(fields.get("s7.pillars")) if "id" in row}
        snapshot_pillars.update(pillars)
        anchors = mapping(snapshot.get("voice_anchors"))
        if not (
            2 <= len(records(anchors.get("golden"))) <= 3
            and len(records(anchors.get("off_brand"))) == 1
        ):
            missing_anchor_snapshots.add(
                (snapshot.get("package_version"), snapshot.get("content_hash"))
            )
        request = data.get("user_request")
        brief_text = " ".join(request.split()).casefold() if isinstance(request, str) else ""
        if (
            case.operation_type != "content.generate_captions"
            or case.expect.state != "succeeded"
            or case.expect.pillar not in pillars
            or data.get("previous_candidates")
            or data.get("revision_instructions")
            or not brief_text
        ):
            excluded += 1
            continue
        if brief_text in briefs:
            duplicates += 1
            continue
        briefs.add(brief_text)
        if case.expect.pillar is not None:
            covered_pillars.add(case.expect.pillar)

    if len(brands) != 1:
        raise ValueError("Golden inventory expects one brand")
    additional_needed = max(0, _PAIR_TARGET - len(briefs))
    unclassified = len(cases) - golden - seeded
    return GoldenInventory(
        total_cases=len(cases),
        golden_tagged=golden,
        seeded_or_synthetic=seeded,
        unclassified=unclassified,
        excluded_golden=excluded,
        duplicate_golden_briefs=duplicates,
        eligible_golden_briefs=len(briefs),
        additional_briefs_needed=additional_needed,
        eligible_pillars=len(covered_pillars),
        snapshot_pillars=len(snapshot_pillars),
        snapshots_without_required_voice_anchors=len(missing_anchor_snapshots),
        structurally_ready=not any(
            (
                additional_needed,
                seeded,
                unclassified,
                excluded,
                duplicates,
                missing_anchor_snapshots,
                snapshot_pillars - covered_pillars,
            )
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("set", type=Path, help="Private eval JSONL for one brand")
    args = parser.parse_args(argv)
    try:
        report = inventory(load_set(args.set).cases)
    except (ValueError, OSError):
        # Parsing errors can contain private data from the source rows.
        print(
            "Golden inventory requires a valid, readable, single-brand eval set.", file=sys.stderr
        )
        return 2
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
