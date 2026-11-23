"""Offline image-worker wire contract (#73 / decision #25)."""

import asyncio
import json
from dataclasses import asdict, replace

import httpx
import pytest

from content_gen.adapters.real.image_worker import (
    HttpImageWorker,
    ImageIdempotencyConflict,
    ImageWorkerProtocolError,
    ImageWorkerUnavailable,
)
from content_gen.ports.image import (
    GenerateImageRequest,
    ImageJob,
    ImageOutput,
    MatteImageRequest,
    SegmentImageRequest,
    SubjectBox,
    UpscaleImageRequest,
)

_GENERATE = GenerateImageRequest("r1", "Quiet landscape", (11, 22), ("#aabbcc",), "images/")
_UPSCALE = UpscaleImageRequest("r2", "images/11.png", "large/")
_SEGMENT = SegmentImageRequest("r3", "photos/source.png", SubjectBox(0.1, 0.2, 0.5, 0.6), "masks/")
_MATTE = MatteImageRequest("r4", "photos/source.png", "masks/subject.png", "masks/")
_OUTPUTS = (
    ImageOutput(11, "images/11.png", 216, 270, "worker", "v1", 20),
    ImageOutput(22, "images/22.png", 216, 270, "worker", "v1", 20),
)
_JOB_BODY: dict[str, object] = {
    "status": "succeeded",
    "outputs": [asdict(output) for output in _OUTPUTS],
}


@pytest.mark.parametrize(
    ("row", "call", "status", "body", "error"),
    [
        ("generate-body", "generate", 202, {"job_id": "j1"}, None),
        ("generate-refs", "generate", 202, {"job_id": "j1"}, None),
        ("upscale-body", "upscale", 202, {"job_id": "j1"}, None),
        ("segment-accepted", "segment", 202, {"job_id": "j1"}, None),  # #95
        ("matte-accepted", "matte", 202, {"job_id": "j1"}, None),  # #95
        ("segment-error-mapping", "segment", 503, {"error": "t0k"}, ImageWorkerUnavailable),  # #95
        ("auth", "generate", 202, {"job_id": "j1"}, None),
        ("job-ok", "job", 200, _JOB_BODY, None),
        ("job-malformed", "job", 200, {**_JOB_BODY, "status": "done"}, ImageWorkerProtocolError),
        ("job-extra-field", "job", 200, {**_JOB_BODY, "extra": 1}, ImageWorkerProtocolError),
        ("conflict", "generate", 409, {"error": "idempotency_conflict"}, ImageIdempotencyConflict),
        ("server-error", "job", 503, None, ImageWorkerUnavailable),
        ("transport-error", "job", 200, None, ImageWorkerUnavailable),
        ("cancel", "cancel", 204, None, None),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_image_worker_contract(
    row: str,
    call: str,
    status: int,
    body: dict[str, object] | None,
    error: type[Exception] | None,
) -> None:
    """#73 / #25: exact bodies, encoded paths, strict parsing and safe typed failures."""

    async def run() -> None:
        requests: list[httpx.Request] = []
        token = "t0k" if row in {"auth", "transport-error"} else None

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if row == "transport-error":
                raise httpx.ConnectError("failed with Bearer t0k", request=request)
            return httpx.Response(status, json=body) if body is not None else httpx.Response(status)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            worker = HttpImageWorker("https://worker.test", auth_token=token, client=client)
            req = (
                replace(_GENERATE, reference_image_keys=("refs/one.png", "refs/two.png"))
                if row == "generate-refs"
                else _GENERATE
            )

            async def invoke() -> str | ImageJob | None:
                if call == "generate":
                    return await worker.generate(req)
                if call == "upscale":
                    return await worker.upscale(_UPSCALE)
                if call == "segment":
                    return await worker.segment(_SEGMENT)
                if call == "matte":
                    return await worker.matte(_MATTE)
                if call == "job":
                    return await worker.job("a/b")
                await worker.cancel("a/b")
                return None

            if error is not None:
                with pytest.raises(error) as exc:
                    await invoke()
                assert "t0k" not in str(exc.value)
                assert "t0k" not in repr(exc.value)
            else:
                result = await invoke()
                if call in {"generate", "upscale", "segment", "matte"}:
                    assert result == "j1"
                elif call == "job":
                    assert result == ImageJob("succeeded", _OUTPUTS)
                else:
                    assert result is None
            assert "t0k" not in repr(worker)
            await worker.aclose()
            assert not client.is_closed

        assert len(requests) == 1
        request = requests[0]
        assert request.headers.get("Authorization") == (f"Bearer {token}" if token else None)
        suffix = "jobs/a%2Fb" + ("/cancel" if call == "cancel" else "")
        path = call if call in {"generate", "upscale", "segment", "matte"} else suffix
        assert request.url.raw_path == f"/v1/images/{path}".encode()
        assert request.method == ("GET" if call == "job" else "POST")
        if call == "generate":
            expected: dict[str, object] = {
                "request_id": "r1",
                "prompt": "Quiet landscape",
                "aspect": "4:5",
                "seeds": [11, 22],
                "palette_hint": ["#aabbcc"],
                "output_prefix": "images/",
            }
            if row == "generate-refs":
                expected["reference_image_keys"] = ["refs/one.png", "refs/two.png"]
            assert json.loads(request.content) == expected
        elif call == "upscale":
            assert json.loads(request.content) == {
                "request_id": "r2",
                "source_key": "images/11.png",
                "output_prefix": "large/",
                "width": 1080,
                "height": 1350,
            }

        elif call == "segment":
            assert json.loads(request.content) == {
                "request_id": "r3",
                "source_key": "photos/source.png",
                "box": {"x": 0.1, "y": 0.2, "w": 0.5, "h": 0.6},
                "output_prefix": "masks/",
            }
        elif call == "matte":
            assert json.loads(request.content) == {
                "request_id": "r4",
                "source_key": "photos/source.png",
                "mask_key": "masks/subject.png",
                "output_prefix": "masks/",
            }

    asyncio.run(run())
