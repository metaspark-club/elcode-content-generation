"""Run decision #25's HTTP client against the cutout worker in process."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Event

import httpx
import pytest
from PIL import Image

from content_gen.adapters.real.image_worker import HttpImageWorker
from content_gen.adapters.real.local_object_store import EncodedLocalObjectStore, LocalObjectStore
from content_gen.pipelines.visuals.image_jobs import ImageJobFailed, run_image_job
from content_gen.ports.image import (
    ImageIdempotencyConflict,
    MatteImageRequest,
    SegmentImageRequest,
    SubjectBox,
)
from workers.cutout.app import make_app
from workers.cutout.masks import Segmenter

_PHOTO = "brand/CON/source:révision+1.jpg"
_TOKEN = "offline-cutout-token"
_FULL_FRAME = SubjectBox(0, 0, 1, 1)


async def _save_photo(store: EncodedLocalObjectStore) -> None:
    with BytesIO() as buffer:
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (80, 60), (14, 27, 40)).save(buffer, format="JPEG", exif=exif)
        await store.put(_PHOTO, buffer.getvalue(), "image/jpeg")


def _half_mask(source: Image.Image) -> Image.Image:
    mask = Image.new("L", source.size)
    middle = source.width // 2
    mask.paste(255, (0, 0, middle, source.height))
    mask.paste(128, (middle, 0, middle + 1, source.height))
    return mask


async def _active() -> None:
    pass


@asynccontextmanager
async def _connect(
    store: EncodedLocalObjectStore, segment: Segmenter
) -> AsyncIterator[tuple[HttpImageWorker, httpx.AsyncClient]]:
    app = make_app(store, segment, auth_token=_TOKEN, model_version="test-v1")
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://worker") as http,
    ):
        yield HttpImageWorker("http://worker", auth_token=_TOKEN, client=http), http


def test_cutout_round_trip(tmp_path: Path) -> None:
    """#25: strict receipts, shared keys, EXIF alignment and a PNG alpha channel."""

    async def run() -> None:
        store = EncodedLocalObjectStore(LocalObjectStore(tmp_path))
        await _save_photo(store)
        assert (tmp_path / "brand/%43ON/source%3Ar%C3%A9vision%2B1.jpg").is_file()
        request = SegmentImageRequest(
            "segment", _PHOTO, SubjectBox(0, 0.25, 0.5, 0.5), "CON/seg:+/"
        )
        async with _connect(store, _half_mask) as (worker, http):
            assert (await http.post("/v1/images/segment", json={})).status_code == 401
            job_id = await worker.segment(request)
            assert await worker.segment(request) == job_id
            with pytest.raises(ImageIdempotencyConflict):
                await worker.segment(replace(request, output_prefix="different"))
            with pytest.raises(ImageIdempotencyConflict):
                await worker.matte(MatteImageRequest(request.request_id, _PHOTO, "mask", "matte"))
            coarse_job = await run_image_job(
                worker, request, check_cancelled=_active, poll_interval_s=0, timeout_s=3
            )
            assert coarse_job.job_id == job_id
            (coarse,) = coarse_job.outputs
            assert (coarse.width, coarse.height, coarse.model, coarse.model_version) == (
                60,
                80,
                "birefnet",
                "test-v1",
            )
            assert coarse.s3_key.startswith("CON/seg:+/")
            await worker.cancel(job_id)
            assert (await worker.job(job_id)).status == "succeeded"
            with Image.open(BytesIO(await store.get(coarse.s3_key))) as image:
                assert (image.format, image.mode, image.size) == ("PNG", "L", (60, 80))
                assert [image.getpixel(point) for point in ((10, 30), (50, 30), (10, 19))] == [
                    255,
                    0,
                    0,
                ]

            matte_job = await run_image_job(
                worker,
                MatteImageRequest("matte", _PHOTO, coarse.s3_key, "CON/matte"),
                check_cancelled=_active,
                poll_interval_s=0,
                timeout_s=3,
            )
            (matte,) = matte_job.outputs
            with Image.open(BytesIO(await store.get(matte.s3_key))) as image:
                assert (image.format, image.mode, image.size) == ("PNG", "LA", (60, 80))
                alpha = image.getchannel("A")
                assert [alpha.getpixel(point) for point in ((10, 30), (50, 30))] == [255, 0]
                edge = alpha.getpixel((15, 30))
                assert isinstance(edge, int)
                assert 0 < edge < 255

    asyncio.run(run())


@pytest.mark.parametrize("value", [0, 255], ids=["empty", "near-full"])
def test_rejects_degenerate_masks(tmp_path: Path, value: int) -> None:
    """#25: unusable segmentation fails the job before publishing an object."""

    def invalid_mask(source: Image.Image) -> Image.Image:
        mask = Image.new("L", source.size, value)
        mask.putpixel((0, 0), 0)
        return mask

    async def run() -> None:
        store = EncodedLocalObjectStore(LocalObjectStore(tmp_path))
        await _save_photo(store)
        async with _connect(store, invalid_mask) as (worker, _):
            request = SegmentImageRequest("degenerate", _PHOTO, _FULL_FRAME, "invalid")
            with pytest.raises(ImageJobFailed, match="empty or nearly full"):
                await run_image_job(
                    worker, request, check_cancelled=_active, poll_interval_s=0, timeout_s=3
                )
            assert not (tmp_path / "invalid").exists()

    asyncio.run(run())


def test_cancel_keeps_gpu_slot_until_inference_returns(tmp_path: Path) -> None:
    """#25: cancelling a running job keeps inference serial and suppresses its output."""
    started, release = Event(), Event()

    def segment(source: Image.Image) -> Image.Image:
        started.set()
        assert release.wait(timeout=5), "Test never released inference"
        return _half_mask(source)

    async def run() -> None:
        store = EncodedLocalObjectStore(LocalObjectStore(tmp_path))
        await _save_photo(store)
        async with _connect(store, segment) as (worker, _):
            first = SegmentImageRequest("first", _PHOTO, _FULL_FRAME, "first")
            second = replace(first, request_id="second", output_prefix="second")
            third = replace(first, request_id="third", output_prefix="third")
            try:
                first_id = await worker.segment(first)
                assert await asyncio.to_thread(started.wait, 3)
                second_id = await worker.segment(second)
                third_id = await worker.segment(third)
                assert (await worker.job(first_id)).status == "running"
                await worker.cancel(first_id)
                await worker.cancel(third_id)
                assert (await worker.job(first_id)).status == "cancelled"
                assert (await worker.job(second_id)).status == "queued"
            finally:
                release.set()
            await run_image_job(
                worker, second, check_cancelled=_active, poll_interval_s=0, timeout_s=3
            )
            assert (await worker.job(third_id)).status == "cancelled"
        assert not (tmp_path / "first").exists()
        assert not (tmp_path / "third").exists()

    asyncio.run(run())
