"""Bounded, cancellable image jobs with request guards and output provenance (#73)."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

from content_gen.operations.runner import OperationCancelled
from content_gen.ports.image import (
    GenerateImageRequest,
    ImageOutput,
    ImagePort,
    ImageRequest,
    ImageWorkerError,
    SegmentImageRequest,
    UpscaleImageRequest,
)

from .design import asset_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageProvenance:
    node: str
    model: str
    model_version: str
    seed: int
    steps: int
    s3_key: str


@dataclass(frozen=True)
class ImageJobResult:
    job_id: str
    outputs: tuple[ImageOutput, ...]
    provenance: tuple[ImageProvenance, ...]


# Public exception name required by #73.
class ImageJobFailed(Exception):  # noqa: N818
    """The worker failed, cancelled, or returned outputs that violate the request."""

    def __init__(self, job_id: str, reason: str) -> None:
        self.job_id = job_id
        self.reason = reason
        super().__init__(f"Image job {job_id} failed: {reason}")


# Public exception name required by #73.
class ImageJobTimeout(Exception):  # noqa: N818
    """The worker exceeded this operation's polling deadline."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        super().__init__(f"Image job {job_id} timed out")


IMAGE_JOB_FAILURES = (ImageJobFailed, ImageJobTimeout, ImageWorkerError)


def asset_receipt(image: ImageOutput) -> dict[str, object]:
    return {
        "asset_id": asset_id(image.s3_key),
        "s3_key": image.s3_key,
        "seed": image.seed,
        "model": image.model,
        "model_version": image.model_version,
        "width": image.width,
        "height": image.height,
    }


def derive_seeds(request_id: str, count: int) -> tuple[int, ...]:
    """Derive 2..4 distinct 31-bit seeds; collisions consume the next SHA-256 index."""
    if type(count) is not int or not 2 <= count <= 4:
        raise ValueError("Seed count must be an integer from 2 to 4")
    seeds: list[int] = []
    index = 0
    while len(seeds) < count:
        digest = sha256(f"{request_id}:{index}".encode()).digest()
        seed = int.from_bytes(digest) % (2**31)
        if seed not in seeds:
            seeds.append(seed)
        index += 1
    return tuple(seeds)


def _validate_outputs(
    job_id: str,
    req: ImageRequest,
    outputs: tuple[ImageOutput, ...],
) -> None:
    if isinstance(req, GenerateImageRequest):
        if len(outputs) != len(req.seeds) or {out.seed for out in outputs} != set(req.seeds):
            raise ImageJobFailed(job_id, "Output seeds do not match the request")
    elif isinstance(req, UpscaleImageRequest):
        if len(outputs) != 1 or (outputs[0].width, outputs[0].height) != (1080, 1350):
            raise ImageJobFailed(job_id, "Upscale outputs must contain one 1080 by 1350 image")
    elif len(outputs) != 1 or outputs[0].seed != 0:
        raise ImageJobFailed(job_id, "Mask jobs must return one image with seed 0")
    for output in outputs:
        if not output.s3_key.startswith(req.output_prefix.rstrip("/") + "/"):
            raise ImageJobFailed(job_id, "Output key is outside the requested prefix")
        if not isinstance(req, GenerateImageRequest | UpscaleImageRequest):
            suffix = output.s3_key.removeprefix(req.output_prefix.rstrip("/") + "/")
            if "\\" in suffix or any(part in {"", ".", ".."} for part in suffix.split("/")):
                raise ImageJobFailed(job_id, "Mask key is outside the requested prefix")
        if output.width <= 0 or output.height <= 0:
            raise ImageJobFailed(job_id, "Output dimensions must be positive")
        if not output.model or not output.model_version or output.steps < 0:
            raise ImageJobFailed(job_id, "Output model provenance is missing or invalid")


async def run_image_job(
    port: ImagePort,
    submit: ImageRequest,
    *,
    check_cancelled: Callable[[], Awaitable[None]],
    timeout_s: float = 120.0,
    poll_interval_s: float = 1.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> ImageJobResult:
    """Submit once, poll to terminal, and return only request-matched output keys."""
    if not isfinite(timeout_s) or timeout_s < 0:
        raise ValueError("Image job timeout must be finite and nonnegative")
    if not isfinite(poll_interval_s) or poll_interval_s < 0:
        raise ValueError("Image job poll interval must be finite and nonnegative")
    await check_cancelled()
    start = clock()
    # Mask jobs are shared across posts, including those submitted by other service instances.
    cancel_on_departure = isinstance(submit, GenerateImageRequest | UpscaleImageRequest)
    if isinstance(submit, GenerateImageRequest):
        job_id = await port.generate(submit)
        node = "image.generate"
    elif isinstance(submit, UpscaleImageRequest):
        job_id = await port.upscale(submit)
        node = "image.upscale"
    elif isinstance(submit, SegmentImageRequest):
        job_id = await port.segment(submit)
        node = "image.segment"
    else:
        job_id = await port.matte(submit)
        node = "image.matte"
    try:
        while True:
            await check_cancelled()
            job = await port.job(job_id)
            if job.status == "succeeded":
                _validate_outputs(job_id, submit, job.outputs)
                provenance = tuple(
                    ImageProvenance(
                        node=node,
                        model=output.model,
                        model_version=output.model_version,
                        seed=output.seed,
                        steps=output.steps,
                        s3_key=output.s3_key,
                    )
                    for output in job.outputs
                )
                for record in provenance:
                    logger.info(
                        "image_output",
                        extra={
                            "job_id": job_id,
                            "node": record.node,
                            "model": record.model,
                            "model_version": record.model_version,
                            "seed": record.seed,
                            "steps": record.steps,
                        },
                    )
                return ImageJobResult(job_id, job.outputs, provenance)
            if job.status == "failed":
                raise ImageJobFailed(job_id, job.error or "failed")
            if job.status == "cancelled":
                raise ImageJobFailed(job_id, "cancelled")
            if clock() - start >= timeout_s:
                raise ImageJobTimeout(job_id)
            await sleep(poll_interval_s)
    except (OperationCancelled, ImageJobTimeout, asyncio.CancelledError):
        if cancel_on_departure:
            with suppress(ImageWorkerError):
                await port.cancel(job_id)
        raise
