"""#78: offline scripts, fixture builders and HTTP harness for both visual operations."""

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from time import monotonic
from typing import cast
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from PIL import Image

from content_gen.adapters.fakes import (
    ApproxFontMetrics,
    FakeLLM,
    FakeOcr,
    FakeVisionLLM,
    Reply,
)
from content_gen.adapters.fakes.asset_locator import FakeAssetLocator
from content_gen.adapters.fakes.image import FakeImageWorker, ImageKnobs
from content_gen.config import Settings
from content_gen.contracts.shared import operation_schema, validate_shared
from content_gen.main import create_app
from content_gen.operations.visual_operations import (
    make_generate_visual_draft_pipeline,
    make_regenerate_background_pipeline,
    make_remove_background_pipeline,
)
from content_gen.pipelines.visuals.state import VisualGraphDeps
from content_gen.ports.asset_locator import AssetLocatorPort, NoAssetLocator
from content_gen.ports.image import ImageJob, SegmentImageRequest, UpscaleImageRequest
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.registry import PromptRegistry
from tests.unit.agents.test_v1_art_director import PROMPT, draft
from tests.unit.agents.test_v3_vision_critic import score

from .caption_scripts import FIXTURES

TEMPLATE = "template_headline_top_v1"
PHOTO_TEMPLATE = "template_photo_hero_v1"
CUTOUT_TEMPLATE = "template_cutout_hero_v1"
PHOTO_KEY = "photos/elcode/source.png"
MASK = "asset_elcode_photo_mask"
SUBJECT_BOX = {"x": 0.22, "y": 0.33, "w": 0.55, "h": 0.45}
PHOTO = "asset_elcode_photo_01"
LOGO = "asset_elcode_logo"
BLOOM_LOGO = "asset_bloom_logo_wordmark_rye"
NOPE = "template_nope_v1"
HEADLINE = "Need different skills for one project?"
BLOOM_HEADLINE = "Bloom bakes a seeded rye loaf."
TONE = "#D9D9D9"
V0 = "visual.poster_copy_planner"
V1 = "visual.art_director"
V2 = "visual.asset_selector"
V3 = "visual.vision_critic"
V4 = "visual.alt_text_writer"


def fixture_request(operation: str, case: str = "happy_path") -> dict[str, object]:
    request = cast(
        dict[str, object],
        json.loads((FIXTURES / operation / f"{case}.request.json").read_bytes()),
    )
    request["request_id"] = str(uuid4())
    return request


def poster_reply(headline: str) -> Reply:
    return Reply.json(
        {
            "slots": {
                "headline": {
                    "text": headline,
                    "source_span": headline,
                    "modified": False,
                    "meaning_risk": "none",
                },
                "subhead": None,
                "cta": None,
                "tag": None,
            },
            "total_words": len(headline.split()),
            "meaning_risk": "none",
            "notes": "Use the approved headline verbatim.",
        }
    )


def direction_reply(
    template: str,
    snapshot: Mapping[str, object],
    *,
    bloom: bool = False,
    cutout: str | None = None,
    subject_box: Mapping[str, float] = SUBJECT_BOX,
    seeds: int = 2,
) -> Reply:
    if bloom:
        out = draft(
            "A folded linen cloth rests on an Oat Milk (#F3E5CB) surface. "
            "Soft window light traces the creases in the cloth and draws a gentle shadow. "
            "The upper area stays open and evenly lit, with the folds gathering in the middle "
            "and the bottom edge fading softly.",
            palette=("#F3E5CB",),
            scrim_colour="#422C36",
            template=template,
        ).model_copy(update={"alt_text_draft": "Folded linen in soft window light."})
    else:
        colours = records(mapping(snapshot["fields"])["s6.colours"])
        grey = next(str(colour["name"]) for colour in colours if colour["hex"] == TONE)
        out = draft(PROMPT.replace("warm light grey", grey.lower()), template=template)
    value = out.model_dump(mode="json")
    value["background"]["seeds"] = seeds
    if cutout:
        value.update(
            cutout={"needed": True, "asset_id": cutout, "reason": "The photo carries the message."},
            subject_box=dict(subject_box),
            scrim={"needed": True, "colour": TONE, "opacity": 0.4},
        )
    return Reply.json(value)


def assets_reply(
    snapshot: Mapping[str, object], logo: str, hero: str | None, *, cutout: str | None = None
) -> Reply:
    usable = {hero: "hero", cutout: "cutout"} if cutout else {hero: "hero"}
    photos = records(mapping(snapshot["retrieval_candidates"])["photos"])
    return Reply.json(
        {
            "logo_choice": logo,
            "ranked": [
                {
                    "id": photo["asset_id"],
                    "fit": 1 if photo["asset_id"] in usable else 0,
                    "use": usable.get(str(photo["asset_id"]), "reject"),
                    "reason": "Fits the visual brief" if photo["asset_id"] in usable else "Skip",
                }
                for photo in photos
            ],
        }
    )


def store_test_photo(worker: FakeImageWorker) -> None:
    with Image.new("RGB", (80, 100), "grey") as image, BytesIO() as buffer:
        image.save(buffer, format="PNG")
        worker.objects[PHOTO_KEY] = buffer.getvalue()


def locate_test_photo(worker: FakeImageWorker, brand_id: str) -> FakeAssetLocator:
    store_test_photo(worker)
    return FakeAssetLocator({(brand_id, PHOTO): PHOTO_KEY})


def passing_scores() -> list[Reply]:
    return [Reply.json(score(82)), Reply.json(score(91))]


async def no_wait(_seconds: float) -> None:
    return None


class VisualWorker(FakeImageWorker):
    """Script OCR using actual output keys; optionally send a real cancel during a poll."""

    def __init__(
        self,
        *,
        reject_rounds: tuple[int, ...] = (),
        fail: bool = False,
        segment_fail: bool = False,
        upscale_fail: bool = False,
        first_delivery: bytes | None = None,
    ) -> None:
        super().__init__(ImageKnobs(steps_until_done=1, fail="gpu oom" if fail else None))
        self.ocr = FakeOcr()
        self.reject_rounds = reject_rounds
        self.segment_fail = segment_fail
        self.upscale_fail = upscale_fail
        self.first_delivery = first_delivery
        self.on_poll: Callable[[], Awaitable[None]] | None = None
        self.cancelled = False

    async def segment(self, req: SegmentImageRequest) -> str:
        if self.segment_fail:
            self.knobs_by_request[req.request_id] = ImageKnobs(fail="segmentation unavailable")
        return await super().segment(req)

    async def upscale(self, req: UpscaleImageRequest) -> str:
        if self.upscale_fail:
            self.knobs_by_request[req.request_id] = ImageKnobs(fail="upscale unavailable")
        return await super().upscale(req)

    async def job(self, job_id: str) -> ImageJob:
        job = await super().job(job_id)
        for output in job.outputs:
            if any(f"/bg{round_no}/" in output.s3_key for round_no in self.reject_rounds):
                self.ocr.texts_by_key[output.s3_key] = "SALE 50"
            if self.first_delivery is not None and output.s3_key.endswith(":upscale/upscaled.png"):
                self.objects[output.s3_key] = self.first_delivery
        if self.on_poll is not None and job.status in {"queued", "running"}:
            callback, self.on_poll = self.on_poll, None
            await callback()
        return job

    async def cancel(self, job_id: str) -> None:
        await super().cancel(job_id)
        self.cancelled = (await super().job(job_id)).status == "cancelled"


@dataclass(frozen=True)
class VisualHarness:
    model: FakeLLM
    vision: FakeVisionLLM
    worker: VisualWorker
    locator: AssetLocatorPort = field(default_factory=NoAssetLocator)
    cutout_enabled: bool = True

    def submit(
        self,
        request: dict[str, object],
        registries: tuple[PromptRegistry, ModelRegistry],
        *,
        cancel: bool = False,
        expected_progress: tuple[str, int] | None = None,
    ) -> dict[str, object]:
        operation = str(request["operation_type"])
        make_pipeline = {
            "content.generate_visual_draft": make_generate_visual_draft_pipeline,
            "content.regenerate_background": make_regenerate_background_pipeline,
            "content.remove_background": make_remove_background_pipeline,
        }[operation]
        deps = VisualGraphDeps(
            model=self.model,
            vision=self.vision,
            image=self.worker,
            store=self.worker,
            ocr=self.worker.ocr,
            metrics=ApproxFontMetrics(),
            prompts=registries[0],
            models=registries[1],
            sleep=no_wait,
            asset_locator=self.locator,
            cutout_enabled=self.cutout_enabled,
        )
        app = create_app(
            Settings(auth_disabled=True, environment="local", store_backend="memory"),
            pipelines={operation: make_pipeline(deps)},
        )
        if cancel:

            async def cancel_at_poll() -> None:
                operation_id = self.worker.requests[-1].request_id.rsplit(":", 1)[0]
                async with AsyncClient(
                    transport=ASGITransport(app=app), base_url="http://test"
                ) as client:
                    response = await client.post(f"/v1/operations/{operation_id}/cancel")
                assert response.status_code == 202, response.text

            self.worker.on_poll = cancel_at_poll
        with TestClient(app) as client:
            response = client.post("/v1/operations", json=request)
            assert response.status_code == 202, response.text
            operation_id = response.json()["operation_id"]
            deadline = monotonic() + 3
            while monotonic() < deadline:
                result = client.get(f"/v1/operations/{operation_id}/result")
                if result.status_code != 202:
                    break
            else:
                pytest.fail(f"{operation} {operation_id} did not finish within three seconds")
            assert result.status_code in (200, 409), result.text
            if expected_progress is not None:
                assert result.status_code == 200, result.text
                status = client.get(f"/v1/operations/{operation_id}")
                assert status.status_code == 200
                validate_shared("operation-status", status.json())
                assert (status.json()["stage"], status.json()["progress_percent"]) == (
                    expected_progress
                )
        body = cast(dict[str, object], result.json())
        if result.status_code == 200:
            validate_shared("operation-result", body)
            validate_shared(operation_schema(operation, "output"), body["output"])
        else:
            validate_shared("operation-status", body)
        assert body["operation_id"] == operation_id
        return body


def assert_error(result: Mapping[str, object], code: str, *, status: str = "failed") -> None:
    assert result["state"] == status, result
    if status == "cancelled":
        assert "error" not in result
    else:
        assert mapping(result["error"])["code"] == code
    assert "output" not in result


def assert_generated_assets(assets: list[Mapping[str, object]], worker: FakeImageWorker) -> None:
    """#142: every receipt is derived from its actual generated object's key."""
    for entry in assets:
        key = str(entry["s3_key"])
        assert entry["asset_id"] == "asset_gen_" + sha256(key.encode()).hexdigest()[:20]
        assert key in worker.objects


def assert_generated_background(
    final: Mapping[str, object], layer: Mapping[str, object], worker: FakeImageWorker
) -> None:
    """#142: the design references the actual upscaled PNG via its receipt."""
    assert layer["role"] == "background"
    assert layer["type"] == "image"
    assert mapping(layer["props"])["asset_id"] == final["asset_id"]
    assert mapping(layer["provenance"])["node"] == "image"
    assert (final["width"], final["height"]) == (1080, 1350)
    with Image.open(BytesIO(worker.read(str(final["s3_key"])))) as image:
        assert image.size == (1080, 1350)
