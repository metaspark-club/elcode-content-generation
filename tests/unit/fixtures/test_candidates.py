"""Protect #49 fixture generation and decision #24 pre-retrieval isolation."""

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest

from content_gen.contracts import validate_payload
from content_gen.fixtures.candidates import generate_candidates

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = "schemas/context_snapshot.schema.json"
CASES = [
    "elcode_full/modular_software",
    "elcode_full/join_the_network",
    "elcode_full/meet_elco",
    "bloom_bakery_full/saturday_box",
    "bloom_bakery_full/country_sourdough",
    "bloom_bakery_full/behind_the_counter",
    "elcode_sparse/custom_software",
]
ID_KEYS = {"facts": "fact_id", "passages": "passage_id", "photos": "asset_id", "logos": "asset_id"}
type Candidates = dict[str, list[dict[str, object]]]


def load_snapshot(stem: str) -> dict[str, object]:
    return cast(
        dict[str, object],
        json.loads(
            (ROOT / "contracts/fixtures/context_snapshot" / f"{stem}.json").read_text(
                encoding="utf-8"
            )
        ),
    )


def references(value: object) -> set[str]:
    """Collect source, revision, evidence and asset references, including nested ones."""
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and key.endswith("_id") and isinstance(item, str):
                found.add(item)
            elif isinstance(key, str) and key.endswith("_ids") and isinstance(item, list):
                found.update(part for part in item if isinstance(part, str))
            found.update(references(item))
    elif isinstance(value, list):
        for item in value:
            found.update(references(item))
    return found


@pytest.mark.parametrize("case", CASES)
def test_committed_candidates(case: str) -> None:
    """#49 / #24, review round 1: isolated pools preserve ledger facts and snapshot logos."""
    snapshot = load_snapshot(case.split("/")[0])
    fixture_path = ROOT / "tests/fixtures/retrieval" / f"{case}.json"
    expected = cast(dict[str, object], json.loads(fixture_path.read_text(encoding="utf-8")))
    brief = cast(str, expected["brief"])
    result = generate_candidates(snapshot, brief)
    actual = {"brief": brief, "retrieval_candidates": result}
    assert actual == expected
    assert json.dumps(actual, ensure_ascii=False, indent=2) + "\n" == fixture_path.read_text(
        encoding="utf-8"
    )
    assert generate_candidates(snapshot, brief) == result

    embedded = deepcopy(snapshot)
    embedded["retrieval_candidates"] = result
    validate_payload(SCHEMA, embedded)
    originals = cast(Candidates, snapshot["retrieval_candidates"])
    ledger = cast(list[dict[str, object]], snapshot["fact_ledger"])
    assert all(fact in ledger for fact in result["facts"])
    assert all(logo in originals["logos"] for logo in result["logos"])
    known_references = references(snapshot)
    for kind, items in result.items():
        # Only passages/photos may be expanded; facts/logos retain their source pool.
        pool_size = len(originals[kind])
        if kind == "facts":
            pool_size = sum(fact in ledger for fact in originals[kind])
        elif kind in {"passages", "photos"} and pool_size:
            pool_size = max(20, pool_size)
        assert len(items) == min(20, pool_size)
        id_key = ID_KEYS[kind]
        original_ids = {cast(str, item[id_key]) for item in originals[kind]}
        assert len({cast(str, item[id_key]) for item in items}) == len(items)
        for item in items:
            identifier = cast(str, item[id_key])
            assert identifier in original_ids or (
                kind in {"passages", "photos"}
                and any(
                    re.fullmatch(re.escape(original) + r"[-_]d[1-9]\d*", identifier)
                    for original in original_ids
                )
            )
            assert references({key: value for key, value in item.items() if key != id_key}) <= (
                known_references
            )


def test_exact_passage_ranks_first() -> None:
    """#49: cosine ranking puts an exact passage-text brief first, not input order."""
    snapshot = load_snapshot("elcode_full")
    passages = cast(Candidates, snapshot["retrieval_candidates"])["passages"]
    target = passages[-1]
    result = generate_candidates(snapshot, cast(str, target["text"]))
    assert result["passages"][0] == target
