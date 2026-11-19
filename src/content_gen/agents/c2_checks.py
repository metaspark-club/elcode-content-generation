"""Bind C2 picks to candidates actually emitted by the budgeted renderers."""

from collections.abc import Mapping

from content_gen.prompts.blocks.core import CandidateRow, Rendered, mapping, records


def unique_candidates(snapshot: Mapping[str, object]) -> dict[str, list[Mapping[str, object]]]:
    """Retain the first occurrence in retrieval order; never choose between conflicting records."""
    retrieved = mapping(snapshot["retrieval_candidates"])
    seen: dict[str, tuple[str, Mapping[str, object]]] = {}
    groups: dict[str, list[Mapping[str, object]]] = {}
    for group, key in (
        ("facts", "fact_id"),
        ("passages", "passage_id"),
        ("photos", "asset_id"),
        ("logos", "asset_id"),
    ):
        groups[group] = []
        for record in records(retrieved.get(group)):
            real_id = str(record[key])
            if real_id in seen:
                if seen[real_id] != (group, record):
                    raise ValueError(f"Conflicting C2 candidate id: {real_id}")
                continue
            seen[real_id] = (group, record)
            groups[group].append(record)
    return groups


def candidate_index(blocks: Mapping[str, Rendered]) -> dict[str, CandidateRow]:
    index: dict[str, CandidateRow] = {}
    for block in blocks.values():
        for row in block.candidates:
            if row.display_id in index and index[row.display_id] != row:
                raise ValueError(f"Ambiguous C2 display id: {row.display_id}")
            index[row.display_id] = row
    return index


def selection_errors(value: dict[str, object], index: Mapping[str, CandidateRow]) -> list[str]:
    """Run after schema validation (which enforces the count, roles and reason length)."""
    errors: list[str] = []
    seen: set[str] = set()
    for group in ("selected", "rejected"):
        for item in records(value[group]):
            display = str(item["id"])
            candidate = index.get(display)
            if candidate is None:
                errors.append(f"Unknown candidate id: {display}")
                continue
            if candidate.real_id in seen:
                errors.append(f"Duplicate candidate: {display}")
            seen.add(candidate.real_id)
            if group == "rejected":
                continue
            if not candidate.selectable:
                errors.append(
                    f"Cannot select non-retrieved, withheld or flagged candidate: {display}"
                )
            role = item["role"]
            if (role == "visual" and candidate.kind != "asset") or (
                role == "proof" and candidate.kind == "asset"
            ):
                errors.append(f"Invalid role {role} for {candidate.kind} {display}")
    return errors
