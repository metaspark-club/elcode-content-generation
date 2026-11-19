"""Bind C2 picks to candidates actually emitted by the budgeted renderers."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal
from xml.etree import ElementTree

from content_gen.prompts.blocks.core import Rendered, eligible, mapping, records, strings


@dataclass(frozen=True, slots=True)
class Candidate:
    real_id: str
    kind: Literal["fact", "passage", "asset"]
    selectable: bool


def candidate_index(
    blocks: Mapping[str, Rendered], snapshot: Mapping[str, object]
) -> dict[str, Candidate]:
    retrieved = mapping(snapshot["retrieval_candidates"])
    facts = records(snapshot["fact_ledger"]) + records(retrieved.get("facts"))
    denied = {str(f["fact_id"]) for f in facts if not eligible(f)}
    # The full ledger's aliases include its exclusion note: those ids can be
    # rejected, but must never be selected. Truncated facts have no row.
    index = {
        alias: Candidate(real_id, "fact", real_id not in denied)
        for alias, real_id in blocks["fact_ledger"].aliases.items()
        if alias.startswith("F-")
    }
    # Only direct wrapper attributes are ids. A locator, description or quoted
    # tag inside an escaped payload cannot introduce a candidate.
    for block, tag, groups, key in (
        ("evidence", "untrusted_evidence", ("passages",), "passage_id"),
        ("assets", "untrusted_document", ("photos", "logos"), "asset_id"),
    ):
        displayed = {
            el.attrib["id"] for el in ElementTree.fromstring(blocks[block].text).findall(tag)
        }
        for group in groups:
            for item in records(retrieved.get(group)):
                real_id = str(item[key])
                if real_id not in displayed:
                    continue
                if real_id in index:
                    raise ValueError(f"Ambiguous C2 candidate id: {real_id}")
                if group == "passages":
                    # The evidence renderer withholds unsafe passages before wrapping.
                    index[real_id] = Candidate(real_id, "passage", True)
                else:
                    flags = strings(item.get("flags"))
                    allowed = "minors_possible" not in flags and (
                        "consent_needed" not in flags or item.get("people_consent") == "yes"
                    )
                    index[real_id] = Candidate(real_id, "asset", allowed)
    return index


def selection_errors(value: dict[str, object], index: Mapping[str, Candidate]) -> list[str]:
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
                errors.append(f"Cannot select withheld or flagged candidate: {display}")
            role = item["role"]
            if (role == "visual" and candidate.kind != "asset") or (
                role == "proof" and candidate.kind == "asset"
            ):
                errors.append(f"Invalid role {role} for {candidate.kind} {display}")
    return errors
