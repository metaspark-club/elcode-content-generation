"""Deterministic, in-process image jobs and PNG objects (#48 / decision #25)."""

import hashlib
import random
import re
import struct
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from math import ceil, floor
from typing import Literal

from PIL import Image

from content_gen.ports.image import (
    GenerateImageRequest,
    ImageIdempotencyConflict,
    ImageJob,
    ImageOutput,
    ImagePort,
    ImageRequest,
    MatteImageRequest,
    SegmentImageRequest,
    UpscaleImageRequest,
)


@dataclass(frozen=True, slots=True)
class ImageKnobs:
    """Visual controls; a request-specific instance replaces the instance defaults.

    Text occupies a top-centre block, except with a busy bottom third: then the
    block moves into the middle third. Text and artifacts never disturb the calm third.
    """

    palette: tuple[str, ...] | None = None
    baked_text: bool = False
    busy_region: Literal["top", "bottom", "none"] = "none"
    artifacts: bool = False
    fail: str | None = None
    steps_until_done: int = 0

    def __post_init__(self) -> None:
        if self.steps_until_done < 0:
            raise ValueError("steps_until_done must be non-negative")
        if self.palette is not None and (
            not self.palette or any(not re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in self.palette)
        ):
            raise ValueError("palette must contain #RRGGBB hex colours")


@dataclass(slots=True)
class _Job:
    request: ImageRequest
    knobs: ImageKnobs
    polls: int = 0
    result: ImageJob | None = None


class FakeImageWorker:
    """ImagePort fake with poll-driven progress and an in-memory object store.

    Every submission attempt is recorded, including retries and conflicting inputs.
    No image is rendered until the job reaches its terminal poll.
    """

    def __init__(
        self,
        knobs: ImageKnobs | None = None,
        knobs_by_request: Mapping[str, ImageKnobs] | None = None,
    ) -> None:
        self.knobs = knobs if knobs is not None else ImageKnobs()
        self.knobs_by_request = dict(knobs_by_request or {})
        self.objects: dict[str, bytes] = {}
        self._object_jobs: dict[str, str] = {}
        self.requests: list[ImageRequest] = []
        self._jobs: dict[str, _Job] = {}
        self._request_jobs: dict[str, str] = {}

    def read(self, key: str) -> bytes:
        return self.objects[key]

    async def get(self, key: str) -> bytes:
        return self.read(key)

    async def generate(self, req: GenerateImageRequest) -> str:
        return self._submit(req)

    async def upscale(self, req: UpscaleImageRequest) -> str:
        return self._submit(req)

    async def segment(self, req: SegmentImageRequest) -> str:
        return self._submit(req)

    async def matte(self, req: MatteImageRequest) -> str:
        return self._submit(req)

    def _submit(self, req: ImageRequest) -> str:
        self.requests.append(req)
        if req.request_id in self._request_jobs:
            job_id = self._request_jobs[req.request_id]
            if self._jobs[job_id].request != req:
                if isinstance(req, SegmentImageRequest | MatteImageRequest):
                    raise ImageIdempotencyConflict("Image worker request ID conflict")
                raise ValueError("request_id reused with different input")
            return job_id
        job_id = f"fake-image-{len(self._jobs) + 1}"
        self._request_jobs[req.request_id] = job_id
        self._jobs[job_id] = _Job(req, self.knobs_by_request.get(req.request_id, self.knobs))
        return job_id

    async def job(self, job_id: str) -> ImageJob:
        state = self._jobs[job_id]
        if state.result is None:
            if state.polls < state.knobs.steps_until_done:
                status: Literal["queued", "running"] = "queued" if state.polls == 0 else "running"
                state.polls += 1
                return ImageJob(status=status, outputs=())
            state.result = self._complete(state, job_id)
        # The public object store can be mutated by a test: never hand out dangling keys.
        for output in state.result.outputs:
            if output.s3_key not in self.objects:
                raise RuntimeError(f"output object missing: {output.s3_key}")
        return state.result

    async def cancel(self, job_id: str) -> None:
        state = self._jobs[job_id]
        if state.result is None:
            state.result = ImageJob(status="cancelled", outputs=())

    def _complete(self, state: _Job, job_id: str) -> ImageJob:
        if state.knobs.fail is not None:
            return ImageJob(status="failed", outputs=(), error=state.knobs.fail)
        req = state.request
        prefix = f"{req.output_prefix.rstrip('/')}/{req.request_id}"
        if isinstance(req, GenerateImageRequest):
            keys = tuple(f"{prefix}/{seed}.png" for seed in req.seeds)
        elif isinstance(req, UpscaleImageRequest):
            keys = (f"{prefix}/upscaled.png",)
        else:
            keys = (f"{prefix}/mask.png",)
        # Preflight the entire batch: a collision must not leave partial outputs.
        if any(key in self.objects and self._object_jobs.get(key) != job_id for key in keys):
            return ImageJob(status="failed", outputs=(), error="output key collision")
        outputs: list[ImageOutput] = []
        if isinstance(req, GenerateImageRequest):
            for seed in req.seeds:
                key = f"{prefix}/{seed}.png"
                self.objects[key] = _render(req, seed, state.knobs)
                self._object_jobs[key] = job_id
                outputs.append(ImageOutput(seed, key, 216, 270, "fake-image", "0", 0))
        else:
            source = self.objects.get(req.source_key)
            if source is None:
                return ImageJob(status="failed", outputs=(), error="source not found")
            coarse_mask = None
            if isinstance(req, MatteImageRequest):
                coarse_mask = self.objects.get(req.mask_key)
                if coarse_mask is None:
                    return ImageJob(status="failed", outputs=(), error="mask not found")
            try:
                width: int
                height: int
                if isinstance(req, UpscaleImageRequest):
                    width, height = req.width, req.height
                    image = _upscale(source, width, height)
                else:
                    image, width, height = _mask(req, source, coarse_mask)
            except (ValueError, OSError, struct.error, zlib.error):
                error = (
                    "invalid source image"
                    if isinstance(req, UpscaleImageRequest)
                    else "invalid source image or mask"
                )
                return ImageJob(status="failed", outputs=(), error=error)
            (key,) = keys
            self.objects[key] = image
            self._object_jobs[key] = job_id
            outputs.append(ImageOutput(0, key, width, height, "fake-image", "0", 0))
        return ImageJob(status="succeeded", outputs=tuple(outputs))


_: type[ImagePort] = FakeImageWorker


def _mask(
    req: SegmentImageRequest | MatteImageRequest, source: bytes, coarse_mask: bytes | None
) -> tuple[bytes, int, int]:
    with Image.open(BytesIO(source)) as photo:
        width, height = photo.size
    if isinstance(req, SegmentImageRequest):
        box = req.box
        with Image.new("L", (width, height)) as mask, BytesIO() as buffer:
            mask.paste(
                255,
                (
                    floor(box.x * width),
                    floor(box.y * height),
                    ceil((box.x + box.w) * width),
                    ceil((box.y + box.h) * height),
                ),
            )
            mask.save(buffer, format="PNG")
            return buffer.getvalue(), width, height
    assert coarse_mask is not None
    # The fake's rectangular binary mask already has clean edges.
    with Image.open(BytesIO(coarse_mask), formats=("PNG",)) as mask:
        if mask.mode != "L" or mask.size != (width, height):
            raise ValueError("Mask must be grayscale and match the source size")
        mask.load()
    return coarse_mask, width, height


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload))
    )


def _png(width: int, height: int, pixels: bytes) -> bytes:
    stride = width * 3
    raw = b"".join(b"\x00" + pixels[y * stride : (y + 1) * stride] for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _render(req: GenerateImageRequest, seed: int, knobs: ImageKnobs) -> bytes:
    width, height = 216, 270
    colours = knobs.palette or req.palette_hint or ("#888888", "#aaaaaa", "#cccccc")
    palette = tuple(bytes.fromhex(colour[1:]) for colour in colours)
    pixels = bytearray(b"".join(palette[y * len(palette) // height] * width for y in range(height)))
    digest = hashlib.sha256(repr((req.request_id, seed, knobs)).encode()).digest()
    rng = random.Random(int.from_bytes(digest))
    if knobs.busy_region != "none":
        start = 0 if knobs.busy_region == "top" else 2 * height // 3
        calm = 2 * height // 3 if knobs.busy_region == "top" else 0
        pixels[calm * width * 3 : (calm + height // 3) * width * 3] = palette[
            -1 if knobs.busy_region == "top" else 0
        ] * (width * height // 3)
        for y in range(start, start + height // 3):
            for x in range(width):
                index = (y * width + x) * 3
                pixels[index : index + 3] = rng.getrandbits(24).to_bytes(3)
    if knobs.baked_text:
        text_offset = height // 3 if knobs.busy_region == "bottom" else 0
        for y in range(text_offset + height // 12, text_offset + height // 4):
            for x in range(width // 4, 3 * width // 4):
                index = (y * width + x) * 3
                pixels[index : index + 3] = b"\x00\x00\x00" if (y // 3) % 2 else b"\xff\xff\xff"
    if knobs.artifacts:
        saturated = (b"\xff\x00\xff", b"\x00\xff\x00", b"\x00\xff\xff")
        artifact_start = height // 3 if knobs.busy_region == "bottom" else 0
        artifact_end = 2 * height // 3 if knobs.busy_region == "top" else height
        for _ in range(48):
            index = (rng.randrange(artifact_start, artifact_end) * width + rng.randrange(width)) * 3
            pixels[index : index + 3] = rng.choice(saturated)
    # A tiny centre-region fingerprint keeps flat-palette images seed-sensitive too.
    index = (height // 2 * width + width // 2) * 3
    pixels[index : index + len(digest)] = digest
    return _png(width, height, bytes(pixels))


def _upscale(source: bytes, width: int, height: int) -> bytes:
    """Nearest-neighbour resample of the fake's RGB8, filter-0 PNG objects."""
    if source[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("invalid PNG")
    sw, sh, depth, colour, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", source[16:29]
    )
    if not sw or not sh or (depth, colour, compression, filtering, interlace) != (8, 2, 0, 0, 0):
        raise ValueError("unsupported PNG format")
    compressed = bytearray()
    offset = 8
    while offset < len(source):
        size = struct.unpack_from(">I", source, offset)[0]
        kind = source[offset + 4 : offset + 8]
        if kind == b"IDAT":
            compressed.extend(source[offset + 8 : offset + 8 + size])
        offset += size + 12
        if kind == b"IEND":
            break
    raw = zlib.decompress(compressed)
    stride = sw * 3 + 1
    if len(raw) != sh * stride or any(raw[y * stride] != 0 for y in range(sh)):
        raise ValueError("invalid PNG scanlines")
    rows = []
    for y in range(sh):
        row = raw[y * stride + 1 : (y + 1) * stride]
        rows.append(
            b"".join(row[(x * sw // width) * 3 : (x * sw // width) * 3 + 3] for x in range(width))
        )
    return _png(width, height, b"".join(rows[y * sh // height] for y in range(height)))
