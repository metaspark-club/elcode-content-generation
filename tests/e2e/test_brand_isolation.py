"""#86 / AGENTS.md rule 4: every non-stub pipeline keeps foreign IDs out of results."""

import asyncio
import json
from dataclasses import asdict
from typing import cast

import pytest

from content_gen.adapters.fakes import FakeLLM, FixtureContextPort, HashEmbedder, Reply
from content_gen.operations.generate_captions import (
    CaptionOperationDeps,
    make_generate_captions_pipeline,
)
from content_gen.pipelines.clarify import ClarifyDeps, run_clarify
from content_gen.pipelines.rewrite_field import RewriteDeps, run_rewrite_caption_field
from tests.e2e.caption_scripts import caption_script, load_snapshot
from tests.e2e.test_clarify import load_fixture, registries, running_operation, validate_output
from tests.e2e.test_rewrite_caption_field import BLOOM_TEXTS, C6, C8, TEXTS, audit, draft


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


@pytest.mark.parametrize("operation", ["generate_captions", "rewrite_caption_field", "clarify"])
@pytest.mark.parametrize("brand", ["bloom_bakery_full", "elcode_full"])
def test_brand_isolation(operation: str, brand: str) -> None:
    """#86 / AGENTS.md rule 4: serialized successful results contain no other brand's IDs."""
    snapshot = load_snapshot(brand)
    foreign = load_snapshot("elcode_full" if brand == "bloom_bakery_full" else "bloom_bakery_full")
    forbidden = snapshot_ids(foreign)
    assert forbidden
    assert forbidden.isdisjoint(snapshot_ids(snapshot))
    bloom = brand == "bloom_bakery_full"
    slug = "bloom" if bloom else "elcode"
    request = load_fixture(f"{operation}/happy_path.request.json")
    request.update(
        brand_id=snapshot["brand_id"],
        request_id=f"req_{slug}_{operation}_isolation",
        package_version_id=f"pkg_{slug}_v1" if bloom else "pkg_elcode_v3",
        context=snapshot,
    )
    for field, prefix in (
        ("caption_revision_id", "cap"),
        ("design_revision_id", "design"),
        ("brief_revision_id", "brief"),
    ):
        if field in request:
            request[field] = f"{prefix}_{slug}_r1"
    del request["snapshot_id"]
    inp = cast(dict[str, object], request["input"])
    if operation == "generate_captions":
        request["input"] = {
            "language": "en",
            "user_request": "Write a post about bread."
            if bloom
            else "Write a post about software.",
        }
        script = caption_script(snapshot)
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
        valid = load_fixture("clarify/happy_path.result.json")["output"]
        script = {"caption.clarifier": [Reply.json(valid)]}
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
                    context=FixtureContextPort(),
                )
            )
            result = await pipeline(record, ctx)
            assert result["status"] == "succeeded"
            assert result["brand_id"] == snapshot["brand_id"]
            validate_output(operation, result["output"])
            return result
        outcome = (
            await run_rewrite_caption_field(
                request,
                snapshot,
                RewriteDeps(model=model, prompts=prompts, models=models, embedder=HashEmbedder()),
                ctx,
            )
            if operation == "rewrite_caption_field"
            else await run_clarify(
                request, ClarifyDeps(model=model, prompts=prompts, models=models), ctx
            )
        )
        assert outcome.status == "ready", outcome
        assert outcome.output is not None
        validate_output(operation, outcome.output)
        return asdict(outcome)

    serialized = json.dumps(asyncio.run(run()))
    model.assert_exhausted()
    assert not {identifier for identifier in forbidden if identifier in serialized}
