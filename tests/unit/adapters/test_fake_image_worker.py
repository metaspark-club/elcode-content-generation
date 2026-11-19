"""Offline image-worker behaviour and visual controls (#48 / decision #25)."""

import asyncio
import struct
import zlib
from collections import Counter
from dataclasses import replace
from itertools import pairwise

import pytest

from content_gen.adapters.fakes.image import FakeImageWorker, ImageKnobs
from content_gen.ports.image import GenerateImageRequest, UpscaleImageRequest

_GENERATE = GenerateImageRequest(
    request_id="generate",
    prompt="A quiet landscape",
    seeds=(11, 22, 33),
    palette_hint=("#8899aa", "#ccddee"),
    output_prefix="images/",
)
_UPSCALE = UpscaleImageRequest(
    request_id="upscale",
    source_key="images/generate/11.png",
    output_prefix="large/",
)


def _png(data: bytes) -> tuple[int, int, bytes]:
    """Read RGB8, non-interlaced, filter-0 PNGs using only the stdlib."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    offset = 8
    compressed = bytearray()
    width = height = 0
    while offset < len(data):
        size = struct.unpack_from(">I", data, offset)[0]
        kind = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + size]
        crc = struct.unpack_from(">I", data, offset + 8 + size)[0]
        assert crc == zlib.crc32(kind + payload)
        if kind == b"IHDR":
            width, height, depth, colour, compression, filtering, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            assert (depth, colour, compression, filtering, interlace) == (8, 2, 0, 0, 0)
        elif kind == b"IDAT":
            compressed.extend(payload)
        elif kind == b"IEND":
            assert size == 0
            assert payload == b""
            assert offset + 12 == len(data)
            break
        offset += size + 12
    else:
        raise AssertionError("PNG must end with an empty IEND chunk")
    raw = zlib.decompress(compressed)
    stride = width * 3 + 1
    assert len(raw) == stride * height
    assert all(raw[y * stride] == 0 for y in range(height))
    return width, height, b"".join(raw[y * stride + 1 : (y + 1) * stride] for y in range(height))


@pytest.mark.parametrize(
    ("scenario", "knobs", "req", "expected"),
    [
        ("generate", ImageKnobs(), _GENERATE, ("succeeded", 3, 216, 270)),
        ("polling", ImageKnobs(steps_until_done=2), _GENERATE, ("succeeded", 3, 216, 270)),
        ("fail", ImageKnobs(fail="deliberate failure"), _GENERATE, ("failed", 0, 0, 0)),
        ("cancel", ImageKnobs(steps_until_done=2), _GENERATE, ("cancelled", 0, 0, 0)),
        ("upscale", ImageKnobs(), _UPSCALE, ("succeeded", 1, 1080, 1350)),
        ("missing", ImageKnobs(), _UPSCALE, ("failed", 0, 0, 0)),
        ("idempotent", ImageKnobs(), _GENERATE, ("succeeded", 3, 216, 270)),
        ("conflict", ImageKnobs(), _GENERATE, ("succeeded", 3, 216, 270)),
        (
            "key-collision",
            ImageKnobs(),
            replace(_GENERATE, output_prefix="images/a", request_id="b"),
            ("failed", 0, 0, 0),
        ),
    ],
)
def test_scenarios(
    scenario: str,
    knobs: ImageKnobs,
    req: GenerateImageRequest | UpscaleImageRequest,
    expected: tuple[str, int, int, int],
) -> None:
    """#48 / decision #25 and review: job lifecycle, idempotency, seeds and key isolation."""

    async def run() -> None:
        fake = FakeImageWorker(knobs=knobs)
        submissions: list[GenerateImageRequest | UpscaleImageRequest] = []
        source: bytes | None = None
        original_objects: dict[str, bytes] | None = None
        if scenario == "key-collision":
            first = replace(_GENERATE, output_prefix="images", request_id="a/b")
            first_job = await fake.generate(first)
            assert (await fake.job(first_job)).status == "succeeded"
            original_objects = dict(fake.objects)
            submissions.append(first)
        if scenario == "upscale":
            source_job = await fake.generate(_GENERATE)
            source_result = await fake.job(source_job)
            source = fake.read(source_result.outputs[0].s3_key)
            submissions.append(_GENERATE)
        if isinstance(req, GenerateImageRequest):
            job_id = await fake.generate(req)
        else:
            job_id = await fake.upscale(req)
        submissions.append(req)
        if scenario == "idempotent":
            assert isinstance(req, GenerateImageRequest)
            assert await fake.generate(req) == job_id
            submissions.append(req)
        elif scenario == "conflict":
            assert isinstance(req, GenerateImageRequest)
            conflict = replace(req, prompt="A different landscape")
            with pytest.raises(ValueError, match=r"^request_id reused with different input$"):
                await fake.generate(conflict)
            submissions.append(conflict)
        elif scenario in {"polling", "cancel"}:
            queued = await fake.job(job_id)
            assert (queued.status, queued.outputs) == ("queued", ())
            if scenario == "cancel":
                await fake.cancel(job_id)
            else:
                running = await fake.job(job_id)
                assert (running.status, running.outputs) == ("running", ())
        result = await fake.job(job_id)
        status, count, width, height = expected
        assert (result.status, len(result.outputs)) == (status, count)
        assert result.error == (
            knobs.fail
            if scenario == "fail"
            else "source not found"
            if scenario == "missing"
            else "output key collision"
            if scenario == "key-collision"
            else None
        )
        if original_objects is not None:
            assert fake.objects == original_objects
        if isinstance(req, GenerateImageRequest) and result.status == "succeeded":
            assert Counter(output.seed for output in result.outputs) == Counter(req.seeds)
        assert fake.requests == submissions
        for output in result.outputs:
            assert (output.width, output.height) == (width, height)
            assert (output.model, output.model_version, output.steps) == ("fake-image", "0", 0)
            suffix = "upscaled" if isinstance(req, UpscaleImageRequest) else str(output.seed)
            assert output.s3_key == f"{req.output_prefix.rstrip('/')}/{req.request_id}/{suffix}.png"
            decoded_width, decoded_height, pixels = _png(fake.read(output.s3_key))
            assert (decoded_width, decoded_height) == (width, height)
            if source is not None:
                assert output.seed == 0
                sw, _, source_pixels = _png(source)
                for x, y in ((0, 0), (539, 674), (1079, 1349)):
                    start = (y * width + x) * 3
                    original = ((y // 5) * sw + x // 5) * 3
                    assert pixels[start : start + 3] == source_pixels[original : original + 3]

    asyncio.run(run())


def test_visual_properties() -> None:
    """#48 and review: bands, striped text, flat calm thirds and seed determinism."""

    async def render(knobs: ImageKnobs) -> tuple[bytes, bytes]:
        fake = FakeImageWorker(
            knobs=ImageKnobs(fail="must be overridden"),
            knobs_by_request={_GENERATE.request_id: knobs},
        )
        job = await fake.job(await fake.generate(_GENERATE))
        return fake.read(job.outputs[0].s3_key), fake.read(job.outputs[1].s3_key)

    palette = ImageKnobs(palette=("#ff0000", "#0000ff"))
    plain, other_seed = asyncio.run(render(palette))
    assert plain == asyncio.run(render(palette))[0]
    assert plain != other_seed
    width, height, pixels = _png(plain)
    assert pixels[(30 * width + 10) * 3 : (30 * width + 10) * 3 + 3] == b"\xff\x00\x00"
    assert pixels[(240 * width + 10) * 3 : (240 * width + 10) * 3 + 3] == b"\x00\x00\xff"

    text_pixels = _png(asyncio.run(render(replace(palette, baked_text=True)))[0])[2]
    contrasts = []
    for image in (pixels, text_pixels):
        contrasts.append(
            sum(
                image[(y * width + x) * 3 : (y * width + x) * 3 + 3]
                in {b"\x00\x00\x00", b"\xff\xff\xff"}
                for y in range(height // 12, height // 4)
                for x in range(width // 4, 3 * width // 4)
            )
        )
    assert contrasts[1] > contrasts[0] + 1000
    block = [
        text_pixels[(y * width + x) * 3 : (y * width + x) * 3 + 3]
        for y in range(height // 12, height // 4)
        for x in range(width // 4, 3 * width // 4)
    ]
    for colour in (b"\x00\x00\x00", b"\xff\xff\xff"):
        assert block.count(colour) >= 0.2 * len(block)
    scan = [
        text_pixels[(y * width + width // 2) * 3 : (y * width + width // 2) * 3 + 3]
        for y in range(height // 12, height // 4)
    ]
    assert (
        sum(
            {before, after} == {b"\x00\x00\x00", b"\xff\xff\xff"}
            for before, after in pairwise(scan)
        )
        >= 4
    )

    busy_pixels = _png(asyncio.run(render(replace(palette, busy_region="top")))[0])[2]
    colours = []
    for start, end in ((0, height // 3), (2 * height // 3, height)):
        colours.append(
            {
                busy_pixels[(y * width + x) * 3 : (y * width + x) * 3 + 3]
                for y in range(start, end)
                for x in range(width)
            }
        )
    assert len(colours[0]) > 100 * len(colours[1])

    for knobs, start, end in (
        (replace(palette, busy_region="top", baked_text=True, artifacts=True), 180, 270),
        (replace(palette, busy_region="bottom", baked_text=True, artifacts=True), 0, 90),
    ):
        calm_pixels = _png(asyncio.run(render(knobs))[0])[2]
        assert (
            len(
                {
                    calm_pixels[(y * width + x) * 3 : (y * width + x) * 3 + 3]
                    for y in range(start, end)
                    for x in range(width)
                }
            )
            == 1
        )
