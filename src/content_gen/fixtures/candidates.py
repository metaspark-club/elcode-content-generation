"""Deterministic, snapshot-local retrieval fixtures (#49, decision #24).

Only passages and photos may be synthetic. Fact candidates must exactly match
confirmed fact ledger entries, and logos are copied unchanged from the snapshot.
Fixture IDs use namespaces such as ``fact_elcode_*`` and ``asset_bloom_*``;
``brand_bloom_bakery`` uses the fixture namespace ``bloom``. No retrieval or
model endpoint is involved. Rank is list order, never an extra schema field.
"""

import hashlib
import math
import re
from collections.abc import Mapping
from copy import deepcopy
from typing import cast

from content_gen.contracts import validate_payload

_SCHEMA = "schemas/context_snapshot.schema.json"
_FIELDS = {
    "facts": ("fact_id", "statement"),
    "passages": ("passage_id", "text"),
    "photos": ("asset_id", "description"),
    "logos": ("asset_id", "description"),
}
_PARAPHRASES = ("In brief: {}", "From the brand: {}", "Brand context: {}")
_VISUALS = ("Visual reference: {}", "Library view: {}", "Image detail: {}")
type Candidates = dict[str, list[dict[str, object]]]


def hash_embed(text: str, dim: int = 64) -> tuple[float, ...]:
    """Signed BLAKE2b word buckets, L2-normalized (including zero for no words)."""
    if dim <= 0:
        raise ValueError("Embedding dimension must be positive")
    buckets = [0.0] * dim
    for token in re.findall(r"\b\w+\b", text.lower()):
        digest = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
        buckets[(digest >> 1) % dim] += 1.0 if digest & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in buckets))
    return tuple(value / norm if norm else 0.0 for value in buckets)


def cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Cosine similarity; zero vectors have zero similarity."""
    if len(a) != len(b):
        raise ValueError("Embedding dimensions must match")
    denominator = math.sqrt(sum(value * value for value in a)) * math.sqrt(
        sum(value * value for value in b)
    )
    if not denominator:
        return 0.0
    return sum(left * right for left, right in zip(a, b, strict=True)) / denominator


def _check_brand(value: object, namespace: str) -> None:
    """Reject foreign fixture IDs, including nested source/revision/evidence IDs."""
    if isinstance(value, dict):
        for key, item in value.items():
            identifiers: list[object] = []
            if key.endswith("_id"):
                identifiers = [item]
            elif key.endswith("_ids") and isinstance(item, list):
                identifiers = item
            for identifier in identifiers:
                if not isinstance(identifier, str) or not re.match(
                    rf"^[a-z]+_{re.escape(namespace)}(?:_|-d)", identifier
                ):
                    raise ValueError(f"ID {identifier!r} is outside fixture brand {namespace!r}")
            _check_brand(item, namespace)
    elif isinstance(value, list):
        for item in value:
            _check_brand(item, namespace)


def _pool(
    originals: list[dict[str, object]], kind: str, per_type: int, seed: int
) -> list[dict[str, object]]:
    if not originals:
        return []
    pool = deepcopy(originals)
    if kind in {"facts", "logos"}:
        return pool
    id_key, text_key = _FIELDS[kind]
    used = {cast(str, item[id_key]) for item in pool}
    # Paired safety variants per photo keep both flags available even when the
    # input already has 20 photos. Ranking and truncation still apply normally.
    target = max(per_type, len(originals) * 3) if kind == "photos" else per_type
    counter = 0
    while len(pool) < target:
        index = counter // 2 if kind == "photos" else counter
        original = originals[(index + seed) % len(originals)]
        distractor = deepcopy(original)
        suffix = "_d" if kind == "photos" else "-d"
        counter += 1
        identifier = f"{original[id_key]}{suffix}{counter}"
        if identifier in used:
            continue
        used.add(identifier)
        distractor[id_key] = identifier
        templates = _VISUALS if kind == "photos" else _PARAPHRASES
        # Safety pairs share a description, giving them identical relevance.
        distractor[text_key] = templates[(index + seed) % len(templates)].format(original[text_key])
        if kind == "photos":
            flags = cast(list[str], distractor["flags"])
            flag = "minors_possible" if counter % 2 else "consent_needed"
            if flag not in flags:
                flags.append(flag)
            distractor["people_consent"] = "yes"
        pool.append(distractor)
    return pool


def generate_candidates(
    snapshot: Mapping[str, object], brief: str, *, per_type: int = 20, seed: int = 0
) -> dict[str, list[dict[str, object]]]:
    """Rank snapshot candidates, expanding only nonempty passage/photo pools.

    Facts and logos are never synthesized; every returned fact must deep-equal
    a confirmed ledger entry. Photo distractors use ``_d<n>`` because schema
    asset IDs cannot contain a hyphen; passage distractors use ``-d<n>``.
    Sources and all other references are copied unchanged. Empty types remain
    empty, including minimal brands. Invalid snapshots or output, facts absent
    from the ledger, foreign namespaces and negative limits raise ValueError.
    The input snapshot is never mutated.
    """
    if per_type < 0:
        raise ValueError("per_type must be nonnegative")
    embedded = deepcopy(dict(snapshot))
    validate_payload(_SCHEMA, embedded)
    brand_id = cast(str, embedded["brand_id"])
    if not brand_id.startswith("brand_"):
        raise ValueError("Fixture brand_id must start with brand_")
    namespace = brand_id.removeprefix("brand_").split("_")[0]
    if not namespace:
        raise ValueError("Fixture brand namespace must not be empty")
    originals = cast(Candidates, embedded["retrieval_candidates"])
    _check_brand(originals, namespace)
    query = hash_embed(brief)
    result: Candidates = {}
    for kind, (id_key, text_key) in _FIELDS.items():
        pool = _pool(originals[kind], kind, per_type, seed)
        _check_brand(pool, namespace)
        result[kind] = sorted(
            pool,
            key=lambda item: (
                -cosine(query, hash_embed(cast(str, item[text_key]))),
                cast(str, item[id_key]),
            ),
        )[:per_type]
    ledger = cast(list[dict[str, object]], embedded["fact_ledger"])
    if any(fact not in ledger for fact in result["facts"]):
        raise ValueError("Fact candidates must be exact copies of confirmed fact_ledger entries")
    embedded["retrieval_candidates"] = result
    validate_payload(_SCHEMA, embedded)
    return result
