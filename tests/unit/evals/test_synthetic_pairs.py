"""Protect #85's public synthetic fixture scope and the offline reference checks."""

from pathlib import Path

import httpx
import pytest

from content_gen.adapters.fakes import FakeLLM, HashEmbedder
from content_gen.agents.c4_checks import LintContext, check_candidate, first_sentence
from content_gen.agents.caption_types import CaptionCandidate
from content_gen.evals.runner import LiveConfig, run_set
from content_gen.evals.sets import FIXTURES, JSON_OBJECT, ROOT, EvalSet, load_set
from content_gen.evals.synthetic_pairs import load_pairs
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping, records, strings
from tests.e2e.caption_scripts import BLOOM, ELCODE, ScriptBrand, caption_script


def test_synthetic_pairs_cover_public_pillars_and_lint() -> None:
    """The public test pairs have scoped pins, anchors, and valid reference captions."""
    cases = load_set("synthetic_pairs").cases
    pairs = {pair.id: pair for pair in load_pairs()}
    snapshots = {
        brand: JSON_OBJECT.validate_json(
            (FIXTURES / "context_snapshot" / f"{brand}_full.json").read_bytes()
        )
        for brand in ("elcode", "bloom_bakery")
    }
    expected_pillars = {
        row["id"]
        for snapshot in snapshots.values()
        for row in records(mapping(snapshot["fields"])["s7.pillars"])
        if isinstance(row["id"], str)
    }
    assert len(cases) == len(pairs) == 22
    assert {pair.pillar for pair in pairs.values()} == expected_pillars
    assert {pair.platform for pair in pairs.values()} == {"instagram", "linkedin"}
    assert len({case.payload()["request_id"] for case in cases}) == len(cases)
    assert len({case.payload()["input_hash"] for case in cases}) == len(cases)
    for case in cases:
        pair = pairs[case.id]
        payload = case.payload()
        data = mapping(payload["input"])
        snapshot = mapping(data["snapshot"])
        assert snapshot == snapshots[pair.brand]
        assert payload["brand_id"] == snapshot["brand_id"]
        assert set(data) == {"language", "user_request", "snapshot"}
        assert data["user_request"] == pair.brief
        assert case.expect.pillar == pair.pillar
        assert case.tags == ["synthetic", "paired_reference"]
        anchors = mapping(snapshot["voice_anchors"])
        assert len(records(anchors["golden"])) in (2, 3)
        assert len(records(anchors["off_brand"])) == 1
        fields = mapping(snapshot["fields"])
        cta = next(row for row in records(fields["s4.ctas"]) if row["id"] == pair.cta_id)
        candidate = CaptionCandidate(
            angle_id="A1",
            title=case.id,
            hook=first_sentence(pair.reference),
            caption=pair.reference,
            cta=str(cta["wording"]),
            cta_id=pair.cta_id,
            hashtags=tuple(word for word in pair.reference.split() if word.startswith("#")),
            claims_used=(),
            assumptions=(),
            language="en",
            char_count=len(pair.reference),
        )
        context = LintContext.from_snapshot(
            snapshot, platform=pair.platform, cta_required=True, fact_ids=frozenset()
        )
        result = check_candidate(candidate, context)
        assert not result.hard, (case.id, result.hard)


@pytest.mark.parametrize(
    ("case_id", "brand"),
    [("synthetic-elcode-market-returns", ELCODE), ("synthetic-bloom-bread-with-soup", BLOOM)],
)
def test_synthetic_pair_captions_use_the_eval_pipeline(
    case_id: str, brand: ScriptBrand, tmp_path: Path
) -> None:
    """One request from each brand passes the operation with offline fake ports."""
    dataset = load_set("synthetic_pairs")
    case = next(row for row in dataset.cases if row.id == case_id)
    snapshot = dict(mapping(mapping(case.payload()["input"])["snapshot"]))
    model = FakeLLM(caption_script(snapshot, brand=brand))

    async def embed(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/embeddings")
        body = JSON_OBJECT.validate_json(request.content)
        vectors = await HashEmbedder().embed(strings(body["input"]))
        return httpx.Response(
            200,
            json={"data": [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)]},
        )

    config = LiveConfig(
        ModelRegistry.from_toml(ROOT / "config" / "models.sovereign.toml"),
        {"SOVEREIGN_API_KEY": "offline-test-key"},
        tmp_path,
        transport=httpx.MockTransport(embed),
        wrap_model=lambda _: model,
    )
    (run,) = run_set(EvalSet(dataset.name, [case]), backend="live", live=config)
    assert run.passed, (run.failure, run.metrics)
    assert any(row.metric == "pillar_match" and row.passed for row in run.metrics)
    assert {call.agent for call in run.call_records} == {"C0", "C1", "C2", "C3", "C5", "C6"}
