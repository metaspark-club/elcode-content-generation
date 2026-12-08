"""SovereignEG text-to-image evaluation behind ImagePort (#90 / #161)."""

import argparse
import asyncio
import base64
import logging
import os
import sys
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx
from PIL import Image
from PIL import __version__ as pillow_version
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from content_gen.adapters.real.local_object_store import LocalObjectStore
from content_gen.operations.concurrency import gather_ordered
from content_gen.ports.image import (
    GenerateImageRequest,
    ImageIdempotencyConflict,
    ImageJob,
    ImageOutput,
    ImagePort,
    ImageWorkerProtocolError,
    ImageWorkerUnavailable,
    MatteImageRequest,
    SegmentImageRequest,
    UpscaleImageRequest,
)
from content_gen.ports.object_store import ObjectStorePort, ObjectWriterPort

_BASE_URL = "https://backend.sovereigneg.com/v1"
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_MAX_BASE64_BYTES = ((_MAX_IMAGE_BYTES + 2) // 3) * 4
_MAX_GENERATION_BYTES = _MAX_BASE64_BYTES + 64 * 1024
_private_io = ContextVar("sovereign_private_io", default=False)
logger = logging.getLogger(__name__)


def _public_log(record: logging.LogRecord) -> bool:
    return not _private_io.get()


@contextmanager
def _quiet_io() -> Iterator[None]:
    token = _private_io.set(True)
    try:
        yield
    finally:
        _private_io.reset(token)


class _ImageJobError(Exception):
    """An adapter error with a fixed, safe message."""


class _ImageData(BaseModel):
    model_config = ConfigDict(strict=True)

    b64_json: str | None = None
    url: str | None = None
    cost: object = None


class _GenerationResponse(BaseModel):
    model_config = ConfigDict(strict=True)

    data: list[_ImageData] = Field(min_length=1, max_length=1)
    model: str | None = None
    cost: object = None
    cost_per_image: object = None
    usage: dict[str, object] | None = None

    def image_cost(self) -> int | float | None:
        usage = self.usage or {}
        # Every generation request asks for one image, so a total cost is also per-image.
        for cost in (
            self.data[0].cost,
            self.cost_per_image,
            usage.get("cost_per_image"),
            self.cost,
            usage.get("cost"),
            usage.get("total_cost"),
        ):
            if (
                isinstance(cost, int | float)
                and not isinstance(cost, bool)
                and 0 <= cost < float("inf")
            ):
                return cost
        return None


@dataclass(slots=True)
class _CallLog:
    status: int | None = None
    cost: int | float | None = None


type _Request = GenerateImageRequest | UpscaleImageRequest


@dataclass(slots=True)
class _JobState:
    request: _Request
    job: ImageJob = field(default_factory=lambda: ImageJob("queued", ()))
    task: asyncio.Task[None] | None = None


async def _read_bounded(response: httpx.Response, limit: int) -> bytes:
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise _ImageJobError("Unexpected response encoding")
    size = response.headers.get("Content-Length")
    if size is not None and int(size) > limit:
        raise _ImageJobError("Image response exceeded the size limit")
    data = bytearray()
    async for chunk in response.aiter_bytes():
        if len(data) + len(chunk) > limit:
            raise _ImageJobError("Image response exceeded the size limit")
        data.extend(chunk)
    return bytes(data)


def _normalized_png(data: bytes) -> tuple[int, int, bytes]:
    with _quiet_io(), Image.open(BytesIO(data)) as image:
        image.load()
        if image.format == "PNG":
            return image.width, image.height, data
        mode = "RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"
        with image.convert(mode) as converted, BytesIO() as output:
            converted.save(output, format="PNG")
            return image.width, image.height, output.getvalue()


def _resized_png(data: bytes, dimensions: tuple[int, int]) -> bytes:
    with _quiet_io(), Image.open(BytesIO(data)) as image, BytesIO() as output:
        width, height = image.size
        scale = min(width // 4, height // 5)
        if scale:
            width, height = 4 * scale, 5 * scale
        left, top = (image.width - width) // 2, (image.height - height) // 2
        mode = "RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"
        with (
            image.crop((left, top, left + width, top + height)) as cropped,
            cropped.convert(mode) as converted,
            converted.resize(dimensions, Image.Resampling.LANCZOS) as resized,
        ):
            resized.save(output, format="PNG")
        return output.getvalue()


class SovereignImageClient:
    """Run synchronous provider requests as cancellable, in-process image jobs."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str,
        model: str,
        size: str,
        supports_seed: bool,
        supports_references: bool,
        writer: ObjectWriterPort,
        reader: ObjectStorePort,
        timeout_s: float = 120.0,
        client: httpx.AsyncClient | None = None,
        parallel_seeds: bool = False,
    ) -> None:
        self._generation_url = f"{base_url.rstrip('/')}/images/generations"
        self._authorization = f"Bearer {api_key}"
        self._model = model
        self._size = size
        self._supports_seed = supports_seed
        self._supports_references = supports_references
        self._writer = writer
        self._reader = reader
        self._parallel_seeds = parallel_seeds
        self._timeout = httpx.Timeout(timeout_s)
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient()
        self._closed = False
        self._jobs: dict[str, _JobState] = {}
        self._request_jobs: dict[str, str] = {}

        # Suppress URL, header and image metadata traces only in adapter I/O contexts.
        core = logging.getLogger("httpcore")
        for library in (logging.getLogger("httpx"), core, *core.getChildren()):
            library.addFilter(_public_log)
        logging.getLogger("PIL.PngImagePlugin").addFilter(_public_log)

    async def generate(self, req: GenerateImageRequest) -> str:
        return self._submit(req)

    async def segment(self, req: SegmentImageRequest) -> str:
        raise ImageWorkerUnavailable("Segmentation is not available on this provider")

    async def matte(self, req: MatteImageRequest) -> str:
        raise ImageWorkerUnavailable("Segmentation is not available on this provider")

    async def upscale(self, req: UpscaleImageRequest) -> str:
        return self._submit(req)

    def _submit(self, req: _Request) -> str:
        if job_id := self._request_jobs.get(req.request_id):
            if self._jobs[job_id].request != req:
                raise ImageIdempotencyConflict("Image request ID conflict")
            return job_id
        if self._closed:
            raise ImageWorkerProtocolError("Image client is closed")
        job_id = uuid4().hex
        state = _JobState(req)
        self._jobs[job_id] = state
        self._request_jobs[req.request_id] = job_id
        state.task = asyncio.create_task(self._run(state))
        return job_id

    def _state(self, job_id: str) -> _JobState:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise ImageWorkerProtocolError("Unknown image job") from None

    async def job(self, job_id: str) -> ImageJob:
        return self._state(job_id).job

    def _cancel(self, state: _JobState) -> asyncio.Task[None] | None:
        if state.job.status in {"queued", "running"}:
            state.job = ImageJob("cancelled", ())
            if state.task is not None:
                state.task.cancel()
        if state.task is not None and not state.task.done():
            return state.task
        return None

    async def cancel(self, job_id: str) -> None:
        if task := self._cancel(self._state(job_id)):
            await asyncio.gather(task, return_exceptions=True)

    async def aclose(self) -> None:
        self._closed = True
        tasks = [task for state in self._jobs.values() if (task := self._cancel(state))]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._owns_client:
            await self._client.aclose()

    async def _run(self, state: _JobState) -> None:
        state.job = ImageJob("running", ())
        req = state.request
        try:
            if isinstance(req, GenerateImageRequest):
                if req.reference_image_keys and not self._supports_references:
                    raise _ImageJobError("Reference images are unsupported")
                # Duplicate seeds share an object key and must preserve write order.
                if self._parallel_seeds and len(set(req.seeds)) == len(req.seeds):
                    generated = await gather_ordered(
                        *(
                            self._generate_one(req.prompt, seed, req.output_prefix)
                            for seed in req.seeds
                        )
                    )
                else:
                    generated = [
                        await self._generate_one(req.prompt, seed, req.output_prefix)
                        for seed in req.seeds
                    ]
                outputs = tuple(generated)
            else:
                outputs = (await self._upscale(req),)
            result = ImageJob("succeeded", outputs)
        except asyncio.CancelledError:
            result = ImageJob("cancelled", ())
        except _ImageJobError as error:
            result = ImageJob("failed", (), str(error))
        except Exception:
            # HTTP, Pillow and storage exceptions may echo private input or paths.
            result = ImageJob("failed", (), "Image job could not be completed")
        if state.job.status != "cancelled":
            state.job = result

    @asynccontextmanager
    async def _request(
        self, request: httpx.Request, node: str
    ) -> AsyncIterator[tuple[httpx.Response, _CallLog]]:
        call = _CallLog()
        start = perf_counter()
        try:
            with _quiet_io():
                response = await self._client.send(
                    request, stream=True, auth=None, follow_redirects=False
                )
                try:
                    call.status = response.status_code
                    if call.status == 429 or 500 <= call.status < 600:
                        raise _ImageJobError("Image provider unavailable")
                    if call.status != 200:
                        raise _ImageJobError("Unexpected image provider HTTP status")
                    yield response, call
                finally:
                    await response.aclose()
        except httpx.RequestError:
            raise _ImageJobError("Image provider transport unavailable") from None
        finally:
            fields: dict[str, object] = {
                "node": node,
                "http_status": call.status,
                "latency_ms": (perf_counter() - start) * 1000,
                "model": self._model,
            }
            if call.cost is not None:
                fields["cost_per_image"] = call.cost
            logger.info("sovereign_image_call", extra=fields)

    async def _download(self, address: str) -> bytes:
        url = httpx.URL(address)
        if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
            raise _ImageJobError("Invalid generated image URL")
        # Build the request without API credentials or injected client default headers/cookies.
        request = httpx.Request(
            "GET",
            url,
            headers={"Accept-Encoding": "identity"},
            extensions={"timeout": self._timeout.as_dict()},
        )
        async with self._request(request, "image.download") as (response, _):
            content_type = response.headers.get("Content-Type", "").lower()
            if not content_type.startswith("image/"):
                raise _ImageJobError("Unexpected generated image content type")
            return await _read_bounded(response, _MAX_IMAGE_BYTES)

    async def _generate_one(self, prompt: str, seed: int, output_prefix: str) -> ImageOutput:
        body: dict[str, object] = {
            "model": self._model,
            "prompt": prompt,
            "n": 1,
            "size": self._size,
        }
        if self._supports_seed:
            body["seed"] = seed
        request = self._client.build_request(
            "POST",
            self._generation_url,
            headers={"Authorization": self._authorization, "Accept-Encoding": "identity"},
            json=body,
            timeout=self._timeout,
        )
        async with self._request(request, "image.generate") as (response, call):
            try:
                payload = _GenerationResponse.model_validate_json(
                    await _read_bounded(response, _MAX_GENERATION_BYTES)
                )
            except ValidationError:
                raise _ImageJobError("Malformed image provider response") from None
            call.cost = payload.image_cost()

        (item,) = payload.data
        if item.b64_json:
            if len(item.b64_json) > _MAX_BASE64_BYTES:
                raise _ImageJobError("Generated image exceeded the size limit")
            data = base64.b64decode(item.b64_json, validate=True)
            if len(data) > _MAX_IMAGE_BYTES:
                raise _ImageJobError("Generated image exceeded the size limit")
        elif item.url:
            data = await self._download(item.url)
        else:
            raise _ImageJobError("Missing image in provider response")
        width, height, png = await asyncio.to_thread(_normalized_png, data)
        key = f"{output_prefix.rstrip('/')}/{seed}.png"
        await self._write(key, png, "image/png")
        return ImageOutput(seed, key, width, height, self._model, payload.model or "sovereigneg", 0)

    async def _upscale(self, req: UpscaleImageRequest) -> ImageOutput:
        source = await self._reader.get(req.source_key)
        png = await asyncio.to_thread(_resized_png, source, (req.width, req.height))
        key = f"{req.output_prefix.rstrip('/')}/upscaled.png"
        await self._write(key, png, "image/png")
        return ImageOutput(0, key, req.width, req.height, "local-resize", pillow_version, 0)

    async def _write(self, key: str, data: bytes, content_type: str) -> None:
        # An injected HTTP or storage dependency may have intercepted cancellation.
        if (task := asyncio.current_task()) is not None and task.cancelling():
            raise asyncio.CancelledError
        await self._writer.put(key, data, content_type)


_: type[ImagePort] = SovereignImageClient


async def _smoke(model: str, prompt: str, out: Path, api_key: str, size: str) -> int:
    store = LocalObjectStore(out)
    worker = SovereignImageClient(
        _BASE_URL,
        api_key=api_key,
        model=model,
        size=size,
        supports_seed=False,
        supports_references=False,
        writer=store,
        reader=store,
    )
    start = perf_counter()
    try:
        # ImagePort requires two to four seeds. Exercise the same generation path once for smoke.
        output = await worker._generate_one(prompt, 0, f"smoke-{uuid4().hex}")
    except _ImageJobError as error:
        print(error, file=sys.stderr)
        return 1
    except Exception:
        print("Image smoke generation failed", file=sys.stderr)
        return 1
    finally:
        await worker.aclose()
    elapsed_ms = (perf_counter() - start) * 1000
    print(f"{output.s3_key} {output.width}x{output.height} {elapsed_ms:.0f} ms")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate one SovereignEG smoke image.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--size", default="896x1120", help="WIDTHxHEIGHT; posts are 4:5")
    args = parser.parse_args()
    if not (api_key := os.environ.get("SOVEREIGN_API_KEY")):
        print("Set SOVEREIGN_API_KEY to run image generation", file=sys.stderr)
        return 2
    return asyncio.run(_smoke(args.model, args.prompt, args.out, api_key, args.size))


if __name__ == "__main__":
    raise SystemExit(main())
