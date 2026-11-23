"""Asynchronous image jobs (decision #25); images travel only as storage keys."""

import re
from dataclasses import dataclass
from typing import Literal, Protocol

_HEX = re.compile(r"#[0-9a-fA-F]{6}")


@dataclass(frozen=True, slots=True)
class GenerateImageRequest:
    request_id: str
    prompt: str
    seeds: tuple[int, ...]
    palette_hint: tuple[str, ...]
    output_prefix: str
    aspect: Literal["4:5"] = "4:5"
    reference_image_keys: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.aspect != "4:5":
            raise ValueError("generate aspect must be 4:5")
        if not 2 <= len(self.seeds) <= 4:
            raise ValueError("generate requires 2 to 4 seeds")
        if any(not _HEX.fullmatch(colour) for colour in self.palette_hint):
            raise ValueError("palette_hint colours must be #RRGGBB hex values")


@dataclass(frozen=True, slots=True)
class UpscaleImageRequest:
    request_id: str
    source_key: str
    output_prefix: str
    width: Literal[1080] = 1080
    height: Literal[1350] = 1350

    def __post_init__(self) -> None:
        if (self.width, self.height) != (1080, 1350):
            raise ValueError("upscale dimensions must be 1080 by 1350")


@dataclass(frozen=True, slots=True)
class SubjectBox:
    """A nonempty rectangle in fractions of the full source photo."""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        if not (
            0 <= self.x < 1
            and self.w > 0
            and self.x + self.w <= 1
            and 0 <= self.y < 1
            and self.h > 0
            and self.y + self.h <= 1
        ):
            raise ValueError("Subject box must be nonempty and inside the source photo")


@dataclass(frozen=True, slots=True)
class SegmentImageRequest:
    request_id: str
    source_key: str
    box: SubjectBox
    output_prefix: str

    def __post_init__(self) -> None:
        if not all(
            value.strip() for value in (self.request_id, self.source_key, self.output_prefix)
        ):
            raise ValueError("Segment request ID, source key and output prefix must be nonempty")


@dataclass(frozen=True, slots=True)
class MatteImageRequest:
    request_id: str
    source_key: str
    mask_key: str
    output_prefix: str

    def __post_init__(self) -> None:
        if not all(
            value.strip()
            for value in (self.request_id, self.source_key, self.mask_key, self.output_prefix)
        ):
            raise ValueError(
                "Matte request ID, source and mask keys and output prefix must be nonempty"
            )


type ImageRequest = (
    GenerateImageRequest | UpscaleImageRequest | SegmentImageRequest | MatteImageRequest
)


@dataclass(frozen=True, slots=True)
class ImageOutput:
    seed: int
    s3_key: str
    width: int
    height: int
    model: str
    model_version: str
    steps: int


@dataclass(frozen=True, slots=True)
class ImageJob:
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    outputs: tuple[ImageOutput, ...]
    error: str | None = None


# Port-level errors so pipelines never import an adapter (#73).
class ImageWorkerError(Exception):
    """Safe image-worker failure; never include headers or response/transport text."""


class ImageWorkerUnavailable(ImageWorkerError):  # noqa: N818
    """Transient transport, timeout, rate-limit or server failure."""


class ImageIdempotencyConflict(ImageWorkerError):  # noqa: N818
    """The request ID was reused with different input."""


class ImageWorkerProtocolError(ImageWorkerError):
    """Unexpected HTTP status or a response outside the worker contract."""


class ImagePort(Protocol):
    """Submit jobs idempotently by request_id and manage them by job ID."""

    async def generate(self, req: GenerateImageRequest) -> str: ...
    async def upscale(self, req: UpscaleImageRequest) -> str: ...
    async def segment(self, req: SegmentImageRequest) -> str: ...
    async def matte(self, req: MatteImageRequest) -> str: ...
    async def job(self, job_id: str) -> ImageJob: ...
    async def cancel(self, job_id: str) -> None: ...
