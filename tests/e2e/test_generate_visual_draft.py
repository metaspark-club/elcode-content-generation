"""#78: exercise V0-V4 through the visual draft HTTP operation with fake ports."""

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import Literal, cast

import pytest
from PIL import Image, ImageDraw

from content_gen.adapters.fakes import ApproxFontMetrics, FakeLLM, FakeVisionLLM, Reply
from content_gen.contracts import ContractViolation
from content_gen.pipelines.visuals.qa import check_design
from content_gen.pipelines.visuals.result_checks import validate_visual_result
from content_gen.pipelines.visuals.template_contrast import contrast_ratio
from content_gen.pipelines.visuals.templates import default_catalogue
from content_gen.ports.asset_locator import AssetLocatorPort, NoAssetLocator
from content_gen.ports.image import (
    GenerateImageRequest,
    MatteImageRequest,
    SegmentImageRequest,
    SubjectBox,
    UpscaleImageRequest,
)
from content_gen.ports.model import ChatMessage, ImageInput, ModelCall, ModelResponse
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping, records, strings
from content_gen.prompts.registry import PromptRegistry
from tests.unit.agents.test_v3_vision_critic import score

from .caption_scripts import BLOOM, load_snapshot, pin_snapshot
from .caption_scripts import registries as shared_registries
from .visual_scripts import (
    BLOOM_HEADLINE,
    BLOOM_LOGO,
    CUTOUT_TEMPLATE,
    HEADLINE,
    LOGO,
    MASK,
    NOPE,
    PHOTO,
    PHOTO_KEY,
    PHOTO_TEMPLATE,
    SUBJECT_BOX,
    TEMPLATE,
    TONE,
    V0,
    V1,
    V2,
    V3,
    V4,
    VisualHarness,
    VisualWorker,
    assert_error,
    assert_generated_assets,
    assert_generated_background,
    assets_reply,
    direction_reply,
    fixture_request,
    locate_test_photo,
    poster_reply,
    store_test_photo,
)

registries = shared_registries


@dataclass(frozen=True)
class Row:
    name: str
    mode: Literal["generate", "asset", "solid"] = "generate"
    template: str = TEMPLATE
    reject_rounds: tuple[int, ...] = ()
    hero: str | None = None
    fail: bool = False
    cancel: bool = False
    bloom: bool = False
    fallback_warning: str | None = None
    score_count: int = 0
    asset_count: int = 0
    candidate_scores: tuple[int, ...] = (82, 91)
    upscale_fail: bool = False
    cutout_case: str | None = None
    cutout_warning: str | None = None


ROWS = (
    Row("happy-generate", score_count=2, asset_count=4),  # #147: run the shared fixture as-is.
    Row(  # MI-080: publish the three best passing images at delivery size in ranked order.
        "three-ranked-candidates", score_count=4, asset_count=7, candidate_scores=(75, 96, 83, 91)
    ),
    Row(  # #78 / #31, #142: use V3 advice for exactly one retry.
        "baked-text-retry", reject_rounds=(0,), score_count=4, asset_count=6
    ),
    Row(  # #147 / #31, #142: preserve scored seeds when falling back to a brand token.
        "critic-gives-up",
        reject_rounds=(0, 1),
        fallback_warning="The background could not be generated; a brand colour was used instead.",
        score_count=4,
        asset_count=4,
    ),
    Row(  # #78 / #31: an eligible brand photo takes precedence over the solid.
        "critic-gives-up-photo",
        reject_rounds=(0, 1),
        hero=PHOTO,
        fallback_warning="The background could not be generated; a brand photo was used instead.",
        score_count=4,
        asset_count=4,
    ),
    Row(  # #78 / #31: an image worker failure goes straight to fallback, not a retry.
        "image-failure",
        fail=True,
        fallback_warning="The background could not be generated; a brand colour was used instead.",
    ),
    Row(  # MI-080: passing seed images cannot be offered when upscaling fails.
        "fallback-has-no-candidates",
        fallback_warning="The background could not be generated; a brand photo was used instead.",
        hero=PHOTO,
        score_count=2,
        asset_count=2,
        upscale_fail=True,
    ),
    Row("photo-mode", mode="asset", template=PHOTO_TEMPLATE, hero=PHOTO),  # #78 / #31: V2 photo.
    Row("solid-mode", mode="solid"),  # #78 / #27, #31: intentional solid, no fallback.
    Row("cancel-mid-image", cancel=True),  # #78 / #73: stop the in-flight worker job.
    Row("bad-template", template=NOPE),  # #78 / #69: reject unknown IDs before running models.
    Row("second-brand", bloom=True, score_count=2, asset_count=4),  # #78 / AGENTS rule 4.
    # #95: only usable, scoped subjects reach the worker and the editable design.
    Row(
        "cutout-layer-added",
        template=CUTOUT_TEMPLATE,
        score_count=2,
        asset_count=5,
        cutout_case="generated",
    ),
    Row(  # MI-081: request-scoped sources unlock the cut-out template and share its cache.
        "cutout-request-photo-source",
        template=CUTOUT_TEMPLATE,
        score_count=2,
        asset_count=5,
        cutout_case="request_source",
    ),
    Row(
        "cutout-cached-mask",
        template=CUTOUT_TEMPLATE,
        score_count=2,
        asset_count=4,
        cutout_case="cached",
    ),
    Row(
        "cutout-consent-dropped",
        template=CUTOUT_TEMPLATE,
        score_count=2,
        asset_count=4,
        cutout_case="consent",
        cutout_warning="cutout_dropped:Consent is not recorded.",
    ),
    Row(
        "cutout-worker-down",
        template=CUTOUT_TEMPLATE,
        score_count=2,
        asset_count=4,
        cutout_case="worker_down",
        cutout_warning="cutout_unavailable",
    ),
    Row(
        "cutout-foreign-brand-dropped",
        template=CUTOUT_TEMPLATE,
        score_count=2,
        asset_count=4,
        cutout_case="foreign",
        cutout_warning="cutout_dropped:photo_out_of_scope",
    ),
    Row(
        "cutout-overlaps-text-dropped",
        template=CUTOUT_TEMPLATE,
        score_count=2,
        asset_count=4,
        cutout_case="overlap",
        cutout_warning="cutout_dropped:subject_box_overlaps_text_or_logo",
    ),
    Row(
        "cutout-no-source-key",
        template=CUTOUT_TEMPLATE,
        score_count=2,
        asset_count=4,
        cutout_case="no_key",
        cutout_warning="cutout_unavailable:no_source_key",
    ),
    Row(
        "cutout-foreign-cached-mask-dropped",
        template=CUTOUT_TEMPLATE,
        score_count=2,
        asset_count=4,
        cutout_case="foreign_mask",
        cutout_warning="cutout_dropped:mask_out_of_scope",
    ),
    Row("cutout-solid-mode-blocked", mode="solid", template=CUTOUT_TEMPLATE, cutout_case="solid"),
    Row(
        "cutout-subject-outside-slot",
        template=CUTOUT_TEMPLATE,
        score_count=2,
        asset_count=4,
        cutout_case="outside_slot",
        cutout_warning="cutout_dropped:subject_box_outside_slot",
    ),
)


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.name)
def test_generate_visual_draft(
    row: Row, registries: tuple[PromptRegistry, ModelRegistry], caplog: pytest.LogCaptureFixture
) -> None:
    """#78: test the actual operation result and visible side effects at fake ports."""
    request = fixture_request(
        "generate_visual_draft", "cutout" if row.cutout_case else "happy_path"
    )
    data = cast(dict[str, object], request["input"])
    caption = cast(dict[str, object], data["approved_caption"])
    brief = cast(dict[str, object], data["brief"])
    snapshot = mapping(data["snapshot"])
    headline, logo = HEADLINE, LOGO
    if row.name != "happy-generate" and not row.cutout_case:
        data.update(
            template_preference=NOPE if row.template == NOPE else None,
            background_mode=row.mode,
            selected_asset_ids=[row.hero] if row.hero else [],
        )
        snapshot = load_snapshot("bloom_bakery_full" if row.bloom else "elcode_full")
        pin_snapshot(request, snapshot)
        brief.update(
            pillar_id="pillar_elcode_p3",
            segment_id="seg_elcode_a",
            objective_id="obj_elcode_o1",
            cta_id="cta_elcode_cta4",
            message_id="msg_elcode_m1",
        )
    cutout_photo = PHOTO
    photo: dict[str, object] = {}
    remove_request = None
    if row.cutout_case:
        data["background_mode"] = row.mode
        photo = cast(
            dict[str, object], records(mapping(snapshot["retrieval_candidates"])["photos"])[0]
        )
        if row.cutout_case == "request_source":
            remove_request = fixture_request("remove_background")
            photo["source_revision_id"] = mapping(remove_request["input"])["source_revision_id"]
            data.update(
                template_preference=None,
                photo_sources=[
                    {"asset_id": PHOTO, "s3_key": PHOTO_KEY},
                    {"asset_id": "asset_other_photo", "s3_key": "other/private/source.png"},
                ],
            )
        elif row.cutout_case in {"cached", "foreign_mask"}:
            photo["mask_asset_id"] = MASK
            if row.cutout_case == "foreign_mask":
                photos = cast(
                    list[dict[str, object]], mapping(snapshot["retrieval_candidates"])["photos"]
                )
                photos.append(
                    {
                        **photo,
                        "brand_id": load_snapshot("bloom_bakery_full")["brand_id"],
                        "asset_id": MASK,
                    }
                )
                photos[-1].pop("mask_asset_id")
        elif row.cutout_case == "consent":
            photo["flags"] = ["consent_needed"]
        elif row.cutout_case == "foreign":
            foreign = load_snapshot("bloom_bakery_full")
            photo.update(brand_id=foreign["brand_id"], asset_id="asset_bloom_foreign_photo")
            cutout_photo = str(photo["asset_id"])
    if row.bloom:
        headline, logo = BLOOM_HEADLINE, BLOOM_LOGO
        caption.update(
            post_id="post_bloom_rye",
            caption=headline,
            claims_used=[{"fact_id": "fact_bloom_007", "text_span": headline}],
        )
        brief.update(
            BLOOM.selection,
            message_id="msg_bloom_m1",
            central_message=headline,
            pillar_reason="The brief is about bread for the table.",
            avoid_repeating=[],
        )
        for angle in cast(list[dict[str, object]], brief["angles"]):
            angle["allowed_fact_ids"] = ["fact_bloom_007"] if angle["id"] == "A1" else []

    selector_snapshot = snapshot
    if row.cutout_case in {"foreign", "foreign_mask"}:
        selector_snapshot = {
            "retrieval_candidates": {"photos": [photo] if row.cutout_case == "foreign_mask" else []}
        }
    subject_box = SUBJECT_BOX
    if row.cutout_case == "overlap":
        subject_box = {**SUBJECT_BOX, "y": 0.12}
    elif row.cutout_case == "outside_slot":
        subject_box = {"x": 0.01, "y": 0.01, "w": 0.03, "h": 0.03}

    # Port barriers prove the ranked case overlaps independent sends without timing sleeps.
    selector_started, previews_started = asyncio.Event(), asyncio.Event()
    vision_started, upscales_started = asyncio.Event(), asyncio.Event()

    class OverlappingSelector(FakeLLM):
        async def chat(
            self,
            call: ModelCall,
            messages: Sequence[ChatMessage],
            json_schema: Mapping[str, object] | None,
        ) -> ModelResponse:
            if call.agent == "V2":
                selector_started.set()
                await asyncio.wait_for(previews_started.wait(), 2)
            return await super().chat(call, messages, json_schema)

    class OverlappingVision(FakeVisionLLM):
        async def chat(
            self,
            call: ModelCall,
            messages: Sequence[ChatMessage],
            images: Sequence[ImageInput],
            json_schema: Mapping[str, object] | None,
        ) -> ModelResponse:
            reply = await super().chat(call, messages, images, json_schema)
            if call.agent == "V3":
                count = len(self.calls)
                if count == 4:
                    vision_started.set()
                if count == 1:
                    await asyncio.wait_for(vision_started.wait(), 2)
            return reply

    class OverlappingWorker(VisualWorker):
        async def generate(self, req: GenerateImageRequest) -> str:
            job = await super().generate(req)
            previews_started.set()
            await asyncio.wait_for(selector_started.wait(), 2)
            return job

        async def upscale(self, req: UpscaleImageRequest) -> str:
            job = await super().upscale(req)
            count = sum(isinstance(request, UpscaleImageRequest) for request in self.requests)
            if count == 3:
                upscales_started.set()
            if count == 1:
                await asyncio.wait_for(upscales_started.wait(), 2)
            return job

    overlapping = row.name == "three-ranked-candidates"
    model = (OverlappingSelector if overlapping else FakeLLM)(
        {}
        if row.template == NOPE
        else {
            V0: [poster_reply(headline)],
            V1: [
                direction_reply(
                    row.template,
                    snapshot,
                    bloom=row.bloom,
                    cutout=cutout_photo if row.cutout_case else None,
                    subject_box=subject_box,
                    seeds=len(row.candidate_scores),
                )
            ]
            * (2 if row.reject_rounds else 1),
            V2: [
                assets_reply(
                    selector_snapshot,
                    logo,
                    row.hero,
                    cutout=cutout_photo if row.cutout_case else None,
                )
            ],
        }
    )
    vision_script: dict[str, list[Reply]] = {}
    if row.asset_count > row.score_count or row.upscale_fail:
        vision_script[V3] = [Reply.json(score(overall)) for overall in row.candidate_scores]
    if row.template != NOPE and not row.cancel:
        description = "Folded linen" if row.bloom else "Folded paper modules"
        vision_script[V4] = [Reply.json({"alt_text": f'{description} with the text "{headline}"'})]
    vision = (OverlappingVision if overlapping else FakeVisionLLM)(vision_script)
    first_delivery = None
    if row.name == "happy-generate":
        # MI-080: only the delivered PNG has the dark headline region.
        with Image.new("RGB", (1080, 1350), "white") as image, BytesIO() as buffer:
            ImageDraw.Draw(image).rectangle((0, 0, 1079, 450), fill="#061329")
            image.save(buffer, format="PNG")
            first_delivery = buffer.getvalue()
    worker = (OverlappingWorker if overlapping else VisualWorker)(
        reject_rounds=row.reject_rounds,
        fail=row.fail,
        segment_fail=row.cutout_case == "worker_down",
        upscale_fail=row.upscale_fail,
        first_delivery=first_delivery,
    )
    locator: AssetLocatorPort = NoAssetLocator()
    if row.cutout_case == "request_source":
        store_test_photo(worker)
    elif row.cutout_case not in {None, "cached", "no_key"}:
        locator = locate_test_photo(worker, str(snapshot["brand_id"]))
    service_logger = logging.getLogger("content_gen")
    service_logger.addHandler(caplog.handler)
    try:
        result = VisualHarness(model, vision, worker, locator).submit(
            request,
            registries,
            cancel=row.cancel,
            expected_progress=("alt_text_writer", 100) if row.name == "happy-generate" else None,
        )
    finally:
        service_logger.removeHandler(caplog.handler)

    if row.cancel:
        assert_error(result, "cancelled", status="cancelled")
        assert worker.cancelled
        return
    if row.template == NOPE or row.cutout_case == "solid":
        assert_error(result, "invalid_request")
        assert not model.calls
        assert not vision.calls
        assert not worker.requests
        return

    assert "output" in result, result
    output = mapping(result["output"])
    document = mapping(output["design_document"])
    layers = records(document["layers"])
    first = layers[0]
    assert document["schema_version"] == 2
    assert all(
        "lines" not in mapping(layer["props"]) for layer in layers if layer["type"] == "text"
    )
    assert first["role"] == "background"
    assert mapping(document["canvas"])["template"] == row.template
    assert output["background_fallback_used"] is (row.fallback_warning is not None)
    assert headline in str(output["alt_text"])

    scores = records(output["vision_scores"])
    assets = records(output["generated_assets"])
    assert len(scores) == row.score_count
    assert len(assets) == row.asset_count
    assert [entry["asset_id"] for entry in scores] == [a["asset_id"] for a in assets[: len(scores)]]
    if overlapping:
        assert tuple(mapping(entry["score"])["overall"] for entry in scores) == row.candidate_scores
    assert mapping(result["provenance"])["seeds"] == list(dict.fromkeys(a["seed"] for a in assets))
    assert_generated_assets(assets, worker)
    candidates = strings(output["background_candidates"])
    if row.mode == "generate" and row.fallback_warning is None:
        by_id = {entry["asset_id"]: entry for entry in assets}
        delivered = [by_id[identifier] for identifier in candidates]
        assert len(delivered) == min(3, len(row.candidate_scores))
        assert_generated_background(delivered[0], first, worker)
        passing = sorted(
            (
                (cast(int, mapping(entry["score"])["overall"]), by_id[entry["asset_id"]]["seed"])
                for entry in scores
                if mapping(entry["score"])["pass"] is True
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        assert [item["seed"] for item in delivered] == [seed for _, seed in passing[:3]]
        for item in delivered:
            assert (item["width"], item["height"]) == (1080, 1350)
            with Image.open(BytesIO(worker.read(str(item["s3_key"])))) as image:
                assert image.size == (1080, 1350)
    elif row.hero:
        assert first["type"] == "image"
        assert mapping(first["props"])["asset_id"] == row.hero
    else:
        assert first["type"] == "shape"
        assert mapping(first["props"])["fill"] == TONE
    if row.cutout_case:
        mask_jobs = [
            req
            for req in worker.requests
            if isinstance(req, SegmentImageRequest | MatteImageRequest)
        ]
        if row.cutout_warning:
            assert row.cutout_warning in cast(list[str], output["warnings"])
            assert all(layer["role"] != "cutout" for layer in layers)
            assert [type(req) for req in mask_jobs] == (
                [SegmentImageRequest] if row.cutout_case == "worker_down" else []
            )
            if row.cutout_case == "foreign":
                assert cutout_photo not in json.dumps(output)
            if row.cutout_case == "foreign_mask":
                assert MASK not in json.dumps(output)
            if row.cutout_case == "overlap":
                assert sum(call.call.prompt_ref.startswith(f"{V1}@") for call in model.calls) == 1
        else:
            cutout = layers[1]
            assert [layer["role"] for layer in layers[:3]] == ["background", "cutout", "scrim"]
            props = mapping(cutout["props"])
            assert (props["asset_id"], props["fit"], props["opacity"]) == (PHOTO, "contain", 1)
            assert props["alt"] == photo["description"]
            assert len(str(props["alt"]).split()) <= 25
            if row.cutout_case == "cached":
                assert not mask_jobs
                assert props["mask_asset_id"] == MASK
            else:
                assert [type(req) for req in mask_jobs] == [SegmentImageRequest, MatteImageRequest]
                segment, matte = mask_jobs
                assert isinstance(segment, SegmentImageRequest)
                assert isinstance(matte, MatteImageRequest)
                assert segment.box == SubjectBox(0, 0, 1, 1)
                # #95: the fixture photo revision has a stable key across layouts and posts.
                digest = (
                    "e98871a87904a8abdc2f424c2393fc30ee9895cd60f37513923ce79839024025"
                    if remove_request is not None
                    else "f77c106a95f0aeb7402c322ff76bb75be34b53d58188a840ef574e90c46cfe13"
                )
                prefix = f"generated/{snapshot['brand_id']}/cutouts/{digest}"
                assert segment.request_id == f"{digest}:segment"
                assert matte.request_id == f"{digest}:matte"
                assert segment.output_prefix == f"{prefix}/segment"
                assert matte.output_prefix == f"{prefix}/matte"
                mask = assets[-1]
                assert props["mask_asset_id"] == mask["asset_id"]
                assert mask["seed"] == 0
                with Image.open(BytesIO(worker.read(str(mask["s3_key"])))) as image:
                    assert image.mode == "L"
                    assert image.size == (80, 100)
                    assert image.getpixel((40, 50)) == 255
                    assert image.getpixel((0, 0)) == 255
                if remove_request is not None:
                    assert mapping(document["canvas"])["template"] == CUTOUT_TEMPLATE
                    assert any(
                        record.getMessage() == "Ignored out-of-scope photo sources"
                        and getattr(record, "dropped_count", None) == 1
                        for record in caplog.records
                    )
                    logged = repr([vars(record) for record in caplog.records])
                    assert PHOTO_KEY not in logged
                    assert "other/private/source.png" not in logged
                    assert str(mask["s3_key"]) not in logged
                    removed = VisualHarness(FakeLLM({}), FakeVisionLLM({}), worker).submit(
                        remove_request, registries, expected_progress=("subject_cutout", 100)
                    )
                    assert removed["output"] == {"mask_asset": mask, "warnings": []}
                    removal_provenance = mapping(removed["provenance"])
                    assert removal_provenance["seeds"] == [0]
                    assert removal_provenance["prompt_version"] is None
                    assert [call["node"] for call in records(removal_provenance["calls"])] == [
                        "image_segment",
                        "image_matte",
                    ]
    if row.fallback_warning:
        assert row.fallback_warning in cast(list[str], output["warnings"])
    if row.fallback_warning or row.mode != "generate":
        assert candidates == []
    if row.mode != "generate":
        assert not worker.requests
    if row.name in {"baked-text-retry", "image-failure"}:
        v1_calls = [call for call in model.calls if call.call.prompt_ref.startswith(f"{V1}@")]
        if row.fail:
            assert len(v1_calls) == 1
            assert not any(call.call.prompt_ref.startswith(f"{V3}@") for call in vision.calls)
        else:
            assert len(v1_calls) == 2
            first_score = mapping(scores[0]["score"])
            assert first_score["pass"] is False
            advice = first_score["retry_advice"]
            assert isinstance(advice, str)
            assert advice
            user = next(msg.content for msg in v1_calls[1].messages if msg.role == "user")
            assert advice in user
            assert all(mapping(entry["score"])["pass"] is True for entry in scores[2:])

    nodes = records(mapping(result["provenance"])["calls"])
    prompts = {str(node["prompt"]).partition("@")[0] for node in nodes}
    if row.name == "photo-mode":
        assert V2 in prompts
    if row.name == "happy-generate":
        assert {V0, V1, V3, V4} <= prompts
        assert any(node["node"] == "image" for node in nodes)
        headline_props = next(
            mapping(layer["props"]) for layer in layers if layer["role"] == "headline"
        )
        assert headline_props["text"] == headline
        plate = next(layer for layer in layers if layer["id"] == "layer_layout_decoration_2")
        assert (
            contrast_ratio(str(headline_props["colour"]), str(mapping(plate["props"])["fill"]))
            >= 4.5
        )
        assert first_delivery is not None
        assert (
            check_design(
                document,
                default_catalogue().get(row.template),
                snapshot,
                metrics=ApproxFontMetrics(),
                image_tones={str(first["id"]): TONE},
                image_bytes={str(mapping(first["props"])["asset_id"]): first_delivery},
            ).issues
            == ()
        )
        damaged_layers = [layer for layer in layers if layer != plate]
        damaged_output = {**output, "design_document": {**document, "layers": damaged_layers}}
        with pytest.raises(ContractViolation, match="Decorations must match the template"):
            validate_visual_result(
                str(request["operation_type"]),
                data,
                damaged_output,
                snapshot,
                str(result["operation_id"]),
            )
    if row.bloom:
        assert result["brand_id"] == snapshot["brand_id"]
        assert str(load_snapshot("elcode_full")["brand_id"]) not in json.dumps(result)
        assert "elcode" not in json.dumps(output).casefold()
        assert (
            mapping(next(layer for layer in layers if layer["role"] == "logo")["props"])["asset_id"]
            == BLOOM_LOGO
        )
