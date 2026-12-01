"""Expand compact #85 test pairs into ordinary caption evaluation requests."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from content_gen.evals.sets import FIXTURES, JSON_OBJECT, ROOT, EvalCase, EvalSet, NonemptyString
from content_gen.prompts.blocks.core import mapping, records, strings

_SNAPSHOTS = {"elcode": "elcode_full.json", "bloom_bakery": "bloom_bakery_full.json"}
_PAIRS = ROOT / "evals" / "reference" / "synthetic_pairs.jsonl"


class SyntheticPair(BaseModel):
    """An editorial reference stays separate from the generated model request."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: Annotated[str, Field(pattern=r"^synthetic-[a-z0-9][a-z0-9-]*$")]
    brand: Literal["elcode", "bloom_bakery"]
    platform: Literal["instagram", "linkedin"]
    pillar: NonemptyString
    cta_id: NonemptyString
    brief: NonemptyString
    reference: NonemptyString


def load_pairs() -> list[SyntheticPair]:
    pairs: list[SyntheticPair] = []
    seen: set[str] = set()
    briefs: set[str] = set()
    references: set[str] = set()
    for number, line in enumerate(_PAIRS.read_text("utf-8").splitlines(), 1):
        try:
            pair = SyntheticPair.model_validate_json(line)
            brief = " ".join(pair.brief.split()).casefold()
            reference = " ".join(pair.reference.split()).casefold()
            if not brief or not reference:
                raise ValueError("Synthetic briefs and references must contain text")
            if pair.id in seen or brief in briefs or reference in references:
                raise ValueError("Duplicate synthetic case ID, brief or reference")
        except ValueError as exc:
            raise ValueError(f"{_PAIRS}: line {number}: {exc}") from exc
        seen.add(pair.id)
        briefs.add(brief)
        references.add(reference)
        pairs.append(pair)
    if not pairs:
        raise ValueError("Synthetic pair set must contain at least one case")
    return pairs


def load_synthetic_pairs() -> EvalSet:
    snapshots = {
        brand: JSON_OBJECT.validate_json(
            (FIXTURES / "context_snapshot" / filename).read_text("utf-8"), strict=True
        )
        for brand, filename in _SNAPSHOTS.items()
    }
    return EvalSet(
        name="synthetic_pairs",
        cases=[_case(pair, snapshots[pair.brand]) for pair in load_pairs()],
    )


def _case(pair: SyntheticPair, snapshot: dict[str, JsonValue]) -> EvalCase:
    fields = mapping(snapshot["fields"])
    pillar = next(
        (row for row in records(fields.get("s7.pillars")) if row["id"] == pair.pillar), None
    )
    if pillar is None or pair.platform not in strings(pillar.get("channels")):
        raise ValueError(f"{pair.id}: expected pillar must support the selected platform")
    if pair.cta_id not in strings(pillar.get("ctas")):
        raise ValueError(f"{pair.id}: reference CTA must belong to the expected pillar")
    data = {"language": "en", "user_request": pair.brief, "snapshot": snapshot}
    digest = sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()
    prefix = "https://elcode.test/evals/synthetic-pairs/"
    snapshot_id = snapshot["snapshot_id"]
    return EvalCase.model_validate(
        {
            "id": pair.id,
            "operation_type": "content.generate_captions",
            "request": {
                "schema_version": 2,
                "request_id": str(uuid5(NAMESPACE_URL, prefix + pair.id)),
                "operation_type": "content.generate_captions",
                "brand_id": snapshot["brand_id"],
                "snapshot_id": snapshot_id,
                "input_hash": f"sha256:{digest}",
                "depends_on": [
                    {
                        "record_type": "package_version",
                        "record_id": str(uuid5(NAMESPACE_URL, f"{prefix}{snapshot_id}/package")),
                        "revision": snapshot["package_version"],
                    },
                    {
                        "record_type": "brief_revision",
                        "record_id": str(uuid5(NAMESPACE_URL, f"{prefix}{pair.id}/brief")),
                        "revision": 1,
                    },
                ],
                "input": data,
            },
            "expect": {"state": "succeeded", "pillar": pair.pillar},
            "tags": ["synthetic", "paired_reference"],
        }
    )
