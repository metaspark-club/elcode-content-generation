"""Offline SovereignEG image adapter scenarios (#90 / #161)."""

import asyncio
import base64
import json
import logging
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image

from content_gen.adapters.real.local_object_store import LocalObjectStore
from content_gen.adapters.real.sovereign_image import SovereignImageClient
from content_gen.ports.image import (
    GenerateImageRequest,
    ImageIdempotencyConflict,
    ImageJob,
    ImageOutput,
    ImageWorkerUnavailable,
    SegmentImageRequest,
    SubjectBox,
    UpscaleImageRequest,
)

_BASE_URL = "https://sovereign.test/v1"
_DOWNLOAD_URL = "https://cdn.test/image?token=signed-secret"
_API_KEY = "private-provider-key"
_MODEL = "flux-2-klein-4b"
_SIZE = "800x1000"
_GENERATE = GenerateImageRequest(
    "r1", "Quiet landscape in muted teal #AADDEE", (11, 22), ("#AADDEE",), "images/"
)


async def _terminal(worker: SovereignImageClient, job_id: str) -> ImageJob:
    async with asyncio.timeout(5):
        # Poll the public job status and yield without a wall-clock delay.
        while (job := await worker.job(job_id)).status in {"queued", "running"}:  # noqa: ASYNC110
            await asyncio.sleep(0)
    return job


@pytest.mark.parametrize(
    "scenario",
    [
        "b64-response",
        "url-response",
        "jpeg-response",
        "webp-response",
        "seed-sent-only-when-supported",
        "idempotent-request-id",
        "request-id-conflict",
        "provider-429",
        "cancel-running-job",
        "overlapping-seeds",
        "upscale-local",
        "segment-unavailable",  # #95: no provider call is made.
    ],
)
def test_sovereign_image_scenario(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, scenario: str
) -> None:
    """#90 / #161: job lifecycle, provider wire format, durable outputs and safe errors."""

    async def run() -> None:
        first_stored = asyncio.Event()

        class ObservableStore(LocalObjectStore):
            async def put(self, key: str, data: bytes, content_type: str) -> None:
                await super().put(key, data, content_type)
                if key == "images/11.png":
                    first_stored.set()

        store = ObservableStore(tmp_path)
        image_buffer = BytesIO()
        with Image.new("RGB", (100, 100), "red") as image:
            image.paste("blue", (10, 0, 90, 100))
            image.save(
                image_buffer,
                format={"jpeg-response": "JPEG", "webp-response": "WEBP"}.get(scenario, "PNG"),
            )
        encoded = image_buffer.getvalue()
        requests: list[httpx.Request] = []
        second_started = asyncio.Event()
        release_second = asyncio.Event()
        seed_supported = scenario in {"seed-sent-only-when-supported", "overlapping-seeds"}

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.method == "GET":
                return httpx.Response(200, content=encoded, headers={"Content-Type": "image/png"})
            if scenario == "provider-429":
                return httpx.Response(429, json={"error": f"{_API_KEY} {_DOWNLOAD_URL}"})
            if scenario == "cancel-running-job" and len(requests) == 2:
                second_started.set()
                await release_second.wait()
            if scenario == "overlapping-seeds":
                if json.loads(request.content)["seed"] == 11:
                    await asyncio.wait_for(second_started.wait(), 2)
                else:
                    second_started.set()
            item = (
                {"url": _DOWNLOAD_URL}
                if scenario == "url-response"
                else {"b64_json": base64.b64encode(encoded).decode("ascii")}
            )
            response: dict[str, object] = {"created": 1, "data": [item], "usage": {"cost": 0.02}}
            if scenario == "b64-response":
                response["model"] = "provider-revision"
            return httpx.Response(200, json=response)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            worker = SovereignImageClient(
                _BASE_URL,
                api_key=_API_KEY,
                model=_MODEL,
                size=_SIZE,
                supports_seed=seed_supported,
                supports_references=False,
                writer=store,
                reader=store,
                timeout_s=5,
                client=client,
                parallel_seeds=scenario in {"overlapping-seeds", "cancel-running-job"},
            )
            try:
                if scenario == "segment-unavailable":
                    with pytest.raises(
                        ImageWorkerUnavailable, match="Segmentation is not available"
                    ):
                        await worker.segment(
                            SegmentImageRequest(
                                "r3", "source.png", SubjectBox(0, 0, 1, 1), "masks/"
                            )
                        )
                    assert requests == []
                    return
                if scenario == "upscale-local":
                    await store.put("source.png", encoded, "image/png")
                    job_id = await worker.upscale(UpscaleImageRequest("r2", "source.png", "large/"))
                    job = await _terminal(worker, job_id)
                    assert job.status == "succeeded", job.error
                    (output,) = job.outputs
                    assert output.s3_key.startswith("large/")
                    assert (output.width, output.height, output.model) == (
                        1080,
                        1350,
                        "local-resize",
                    )
                    with Image.open(BytesIO(await store.get(output.s3_key))) as resized:
                        assert resized.size == (1080, 1350)
                        assert resized.format == "PNG"
                        assert resized.getpixel((0, 675)) == (0, 0, 255)
                    assert requests == []
                    return

                job_id = await worker.generate(_GENERATE)
                if scenario == "idempotent-request-id":
                    assert await worker.generate(replace(_GENERATE)) == job_id
                if scenario == "request-id-conflict":
                    with pytest.raises(ImageIdempotencyConflict):
                        await worker.generate(replace(_GENERATE, prompt="Different landscape"))
                if scenario == "cancel-running-job":
                    async with asyncio.timeout(5):
                        await second_started.wait()
                        await first_stored.wait()
                    assert (await worker.job(job_id)).status == "running"
                    await worker.cancel(job_id)
                    release_second.set()

                job = await _terminal(worker, job_id)
                if scenario == "provider-429":
                    assert job.status == "failed"
                    assert job.outputs == ()
                    assert job.error
                    for private in (_API_KEY, _BASE_URL, _DOWNLOAD_URL):
                        assert private not in job.error
                        assert private not in caplog.text
                    assert any(
                        record.__dict__.get("http_status") == 429 for record in caplog.records
                    )
                elif scenario == "cancel-running-job":
                    assert job == ImageJob("cancelled", ())
                    assert await store.get("images/11.png") == encoded
                    with pytest.raises(KeyError):
                        await store.get("images/22.png")
                else:
                    version = "provider-revision" if scenario == "b64-response" else "sovereigneg"
                    assert job == ImageJob(
                        "succeeded",
                        tuple(
                            ImageOutput(seed, f"images/{seed}.png", 100, 100, _MODEL, version, 0)
                            for seed in _GENERATE.seeds
                        ),
                    )
                    for output in job.outputs:
                        stored = await store.get(output.s3_key)
                        if scenario in {"jpeg-response", "webp-response"}:
                            with (
                                Image.open(BytesIO(stored)) as actual,
                                Image.open(BytesIO(encoded)) as source,
                            ):
                                assert actual.format == "PNG"
                                assert actual.tobytes() == source.convert(actual.mode).tobytes()
                        else:
                            assert stored == encoded
                    if scenario == "idempotent-request-id":
                        assert await worker.generate(_GENERATE) == job_id
            finally:
                await worker.aclose()
                assert not client.is_closed

        posts = [request for request in requests if request.method == "POST"]
        seeds = (11,) if scenario == "provider-429" else _GENERATE.seeds
        assert len(posts) == len(seeds)
        for request, seed in zip(posts, seeds, strict=True):
            assert str(request.url) == f"{_BASE_URL}/images/generations"
            assert request.headers["Authorization"] == f"Bearer {_API_KEY}"
            expected: dict[str, object] = {"model": _MODEL, "prompt": _GENERATE.prompt, "n": 1}
            expected["size"] = _SIZE
            if seed_supported:
                expected["seed"] = seed
            assert json.loads(request.content) == expected
        downloads = [request for request in requests if request.method == "GET"]
        if scenario == "url-response":
            assert [str(request.url) for request in downloads] == [_DOWNLOAD_URL, _DOWNLOAD_URL]
            assert all("Authorization" not in request.headers for request in downloads)
            assert _DOWNLOAD_URL not in caplog.text
        else:
            assert not downloads
        if scenario == "b64-response":
            calls = [
                record
                for record in caplog.records
                if record.__dict__.get("node") == "image.generate"
            ]
            assert len(calls) == 2
            for call in calls:
                assert call.__dict__["model"] == _MODEL
                assert call.__dict__["http_status"] == 200
                assert call.__dict__["latency_ms"] >= 0
                assert call.__dict__["cost_per_image"] == 0.02

    with caplog.at_level(logging.DEBUG):
        asyncio.run(run())
