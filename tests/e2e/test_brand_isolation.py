"""#86 and #121 / AGENTS.md rule 4: keep foreign items out of prompts and results."""

import asyncio
import json
import logging
from dataclasses import replace
from typing import cast
from uuid import uuid4

import pytest

from content_gen.adapters.fakes import FakeLLM, FakeVisionLLM, HashEmbedder, Reply
from content_gen.operations.generate_captions import (
    CaptionOperationDeps,
    make_generate_captions_pipeline,
)
from content_gen.operations.serialization import result_body
from content_gen.pipelines.clarify import ClarifyDeps, make_clarify_pipeline
from content_gen.pipelines.rewrite_field import RewriteDeps, make_rewrite_caption_field_pipeline
from content_gen.prompts.blocks.core import mapping, records
from tests.e2e.caption_scripts import ENGLISH, caption_script, load_snapshot, pin_snapshot
from tests.e2e.test_clarify import (
    clarify_model_reply,
    load_fixture,
    registries,
    running_operation,
    validate_output,
)
from tests.e2e.test_rewrite_caption_field import BLOOM_TEXTS, C6, C8, TEXTS, audit, draft
from tests.e2e.visual_scripts import (
    HEADLINE,
    LOGO,
    PHOTO,
    PHOTO_TEMPLATE,
    V0,
    V1,
    V2,
    V4,
    VisualHarness,
    VisualWorker,
    assets_reply,
    direction_reply,
    fixture_request,
    poster_reply,
)


def snapshot_ids(value: object) -> set[str]:
    """Collect ID definitions and references, including nested campaign/asset metadata."""
    if isinstance(value, dict):
        result: set[str] = set()
        for key, item in value.items():
            if (key == "id" or key.endswith("_id")) and isinstance(item, str):
                result.add(item)
            elif key.endswith("_ids") and isinstance(item, list):
                result.update(identifier for identifier in item if isinstance(identifier, str))
            result.update(snapshot_ids(item))
        return result
    if isinstance(value, list):
        return set().union(*(snapshot_ids(item) for item in value))
    return set()


def overlapping_citations(script: dict[str, list[Reply]]) -> None:
    first = "EL-OS gives clients software designed around their needs"
    second = "is designed as modular custom software"
    combined = f"{first} and {second}."
    first_fact, second_fact = "F-002", "F-012"

    plan = json.loads(script["caption.strategist"][0].content)
    plan["angles"][0]["allowed_fact_ids"].append(second_fact)
    script["caption.strategist"] = [Reply.json(plan)]
    evidence = json.loads(script["caption.evidence_selector"][0].content)
    evidence["selected"].append({**evidence["selected"][0], "id": second_fact})
    script["caption.evidence_selector"] = [Reply.json(evidence)]
    draft = json.loads(script["caption.copywriter"][0].content)
    caption = draft["candidates"][0]
    text = caption["caption"].replace(first + ".", combined)
    caption.update(
        caption=text,
        char_count=len(text),
        claims_used=[
            {"fact_id": first_fact, "text_span": combined},
            {"fact_id": second_fact, "text_span": second},
        ],
    )
    script["caption.copywriter"] = [Reply.json(draft)]
    audit = json.loads(script["caption.claim_auditor"][0].content)
    claims = audit["audits"][0]["claims"]
    claims[0]["span"] = first
    claims.append({**claims[0], "fact_id": second_fact, "span": second})
    script["caption.claim_auditor"] = [Reply.json(audit)]


@pytest.mark.parametrize(
    ("operation", "brand", "overlap"),
    [
        (operation, brand, False)
        for operation in ("generate_captions", "rewrite_caption_field", "clarify")
        for brand in ("bloom_bakery_full", "elcode_full")
    ]
    + [
        # #160: overlapping C3 declarations can cite distinct, non-overlapping C6 assertions.
        pytest.param("generate_captions", "elcode_full", True, id="overlapping-caption-citations")
    ],
)
def test_brand_isolation(operation: str, brand: str, overlap: bool) -> None:
    """#86 / AGENTS.md rule 4: serialized successful results contain no other brand's IDs."""
    snapshot = load_snapshot(brand)
    foreign = load_snapshot("elcode_full" if brand == "bloom_bakery_full" else "bloom_bakery_full")
    forbidden = snapshot_ids(foreign)
    assert forbidden
    assert forbidden.isdisjoint(snapshot_ids(snapshot))
    bloom = brand == "bloom_bakery_full"
    request = load_fixture(f"{operation}/happy_path.request.json")
    request["request_id"] = str(uuid4())
    inp = cast(dict[str, object], request["input"])
    if operation == "generate_captions":
        request["input"] = {
            "language": "en",
            "user_request": "Write a post about bread."
            if bloom
            else "Write a post about software.",
        }
        if overlap:
            cited = {"fact_elcode_002", "fact_elcode_012"}
            snapshot["fact_ledger"] = sorted(
                records(snapshot["fact_ledger"]), key=lambda row: row["fact_id"] not in cited
            )
            retrieved = cast(dict[str, object], snapshot["retrieval_candidates"])
            retrieved["facts"] = [
                row for row in records(retrieved["facts"]) if row["fact_id"] in cited
            ]
        script = caption_script(snapshot)
        if overlap:
            overlapping_citations(script)
    elif operation == "rewrite_caption_field":
        texts = BLOOM_TEXTS if bloom else TEXTS
        inp.update(
            current_text="What are you planning?",
            caption="What are you planning?\n\nBring something to the table.",
            max_chars=55,
            comment="Use direct language.",
        )
        script = {C8: [draft("good", texts)], C6: [audit("pass", texts)]}
    else:
        valid = clarify_model_reply()
        script = {"caption.clarifier": [Reply.json(valid)]}
    pin_snapshot(request, snapshot)
    model = FakeLLM(script)
    prompts, models = registries()

    async def run() -> object:
        _, record, ctx = await running_operation(request)
        if operation == "generate_captions":
            pipeline = make_generate_captions_pipeline(
                CaptionOperationDeps(
                    model=model,
                    prompts=prompts,
                    models=models,
                    embedder=HashEmbedder(),
                )
            )
        elif operation == "rewrite_caption_field":
            pipeline = make_rewrite_caption_field_pipeline(
                RewriteDeps(model=model, prompts=prompts, models=models, embedder=HashEmbedder())
            )
        else:
            pipeline = make_clarify_pipeline(
                ClarifyDeps(model=model, prompts=prompts, models=models)
            )
        outcome = await pipeline(record, ctx)
        assert outcome.state == "succeeded", outcome
        validate_output(operation, outcome.output)
        return result_body(record, replace(outcome, provenance=ctx.provenance.result_provenance()))

    serialized = json.dumps(asyncio.run(run()))
    model.assert_exhausted()
    assert not {identifier for identifier in forbidden if identifier in serialized}


@pytest.mark.parametrize(
    "foreign_kind",
    [
        pytest.param("fact", id="foreign-fact-dropped"),
        pytest.param("photo", id="foreign-photo-dropped"),
        pytest.param("passage", id="foreign-passage-dropped"),
        pytest.param(None, id="all-own-items-kept"),
    ],
)
def test_snapshot_item_brand(foreign_kind: str | None, caplog: pytest.LogCaptureFixture) -> None:
    """#121 / AGENTS.md rule 4: only own candidates render and pass eligibility checks."""
    snapshot = load_snapshot("elcode_full")
    candidates = cast(dict[str, list[dict[str, object]]], snapshot["retrieval_candidates"])
    foreign_brand = load_snapshot("bloom_bakery_full")["brand_id"]
    prompts, models = registries()

    if foreign_kind == "photo":
        foreign_id = "asset_elcode_photo_foreign"
        description = "Purple ink on a folded paper lantern."
        foreign = {
            **candidates["photos"][0],
            "asset_id": foreign_id,
            "description": description,
            "brand_id": foreign_brand,
        }
        valid_ranking = assets_reply(snapshot, LOGO, PHOTO)
        candidates["photos"].insert(0, foreign)
        request = fixture_request("generate_visual_draft")
        data = cast(dict[str, object], request["input"])
        data.update(background_mode="asset", template_preference=None, selected_asset_ids=[])
        cast(dict[str, object], data["brief"]).update(
            pillar_id="pillar_elcode_p3",
            segment_id="seg_elcode_a",
            objective_id="obj_elcode_o1",
            cta_id="cta_elcode_cta4",
            message_id="msg_elcode_m1",
        )
        pin_snapshot(request, snapshot)
        model = FakeLLM(
            {
                V0: [poster_reply(HEADLINE)],
                V1: [direction_reply(PHOTO_TEMPLATE, snapshot)],
                V2: [assets_reply(snapshot, LOGO, foreign_id), valid_ranking],
            }
        )
        vision = FakeVisionLLM({V4: [Reply.json({"alt_text": f'Paper cards with "{HEADLINE}"'})]})
        result = VisualHarness(model, vision, VisualWorker()).submit(request, (prompts, models))
        layers = records(mapping(mapping(result["output"])["design_document"])["layers"])
        assert mapping(layers[0]["props"])["asset_id"] == PHOTO
        initial_selector = next(call for call in model.calls if call.call.prompt_ref.startswith(V2))
        prompt = "\n".join(message.content for message in initial_selector.messages)
        assert foreign_id not in prompt
        assert description not in prompt
        model.assert_exhausted()
        return

    request = fixture_request("generate_captions")
    request["input"] = {"language": "en", "user_request": ENGLISH}
    own_fact = next(fact for fact in candidates["facts"] if fact["fact_id"] == "fact_elcode_002")
    snapshot["fact_ledger"] = [own_fact]
    candidates["facts"] = [own_fact]
    for group in ("passages", "photos", "logos"):
        candidates[group] = candidates[group][:1]
    if foreign_kind == "fact":
        foreign_id = "fact_elcode_999"
        text = "The lantern is assembled from sheets of tracing paper."
        fact = {
            **candidates["facts"][0],
            "fact_id": foreign_id,
            "statement": text,
            "brand_id": foreign_brand,
        }
        snapshot["fact_ledger"] = [own_fact, fact]
        candidates["facts"].append(fact)
    elif foreign_kind == "passage":
        foreign_id = "passage_elcode_foreign"
        text = "A paper lantern casts a purple shadow across the room."
        candidates["passages"].insert(
            0,
            {
                **candidates["passages"][0],
                "passage_id": foreign_id,
                "text": text,
                "brand_id": foreign_brand,
            },
        )
    else:
        # A valid opaque ID can resemble a fixture ID from a different brand.
        candidates["passages"][0]["passage_id"] = "passage_bloom_opaque"

    pin_snapshot(request, snapshot)
    model = FakeLLM(caption_script(snapshot))

    async def run() -> dict[str, object]:
        _, record, ctx = await running_operation(request)
        pipeline = make_generate_captions_pipeline(
            CaptionOperationDeps(
                model=model, prompts=prompts, models=models, embedder=HashEmbedder()
            )
        )
        outcome = await pipeline(record, ctx)
        assert outcome.state == "succeeded", outcome
        return result_body(record, replace(outcome, provenance=ctx.provenance.result_provenance()))

    result = asyncio.run(run())
    model.assert_exhausted()
    evidence_prompt = "\n".join(
        message.content
        for call in model.calls
        if call.call.prompt_ref.startswith(("caption.evidence_selector@", "caption.copywriter@"))
        for message in call.messages
    )
    assert evidence_prompt
    warnings = [
        warning
        for warning in caplog.records
        if warning.name == "content_gen.operations.snapshot" and warning.levelno == logging.WARNING
    ]
    if foreign_kind is None:
        for group, key in (
            ("facts", "statement"),
            ("passages", "text"),
            ("photos", "description"),
            ("logos", "description"),
        ):
            missing = [
                item[key] for item in candidates[group] if str(item[key]) not in evidence_prompt
            ]
            assert not missing, (group, missing)
        assert not warnings
    else:
        assert foreign_id not in evidence_prompt
        assert text not in evidence_prompt
        assert foreign_id not in json.dumps(result)
        assert len(warnings) == (2 if foreign_kind == "fact" else 1)
        for warning in warnings:
            assert foreign_id in warning.getMessage()
            assert foreign_kind in warning.getMessage()
            assert text not in warning.getMessage()
