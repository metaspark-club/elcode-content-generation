"""Doc 12 V3 / #74: measure rendered pixels rather than trusting the prompt palette."""

import asyncio

import pytest

from content_gen.adapters.fakes.image import FakeImageWorker, ImageKnobs
from content_gen.ports.image import GenerateImageRequest

_PALETTE = ("#D9D9D9", "#F26A1B")
_THIRDS = (
    ("top", {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1 / 3}),
    ("bottom", {"x": 0.0, "y": 2 / 3, "w": 1.0, "h": 1 / 3}),
)


async def _png(knobs: ImageKnobs) -> bytes:
    worker = FakeImageWorker(knobs)
    job_id = await worker.generate(GenerateImageRequest("signals", "Paper", (4, 5), (), "png"))
    job = await worker.job(job_id)
    return worker.read(job.outputs[0].s3_key)


@pytest.mark.parametrize(
    ("case", "knobs", "palette"),
    [
        ("clean", ImageKnobs(palette=_PALETTE), _PALETTE),
        ("busy-top", ImageKnobs(palette=_PALETTE, busy_region="top"), _PALETTE),
        ("far-colour", ImageKnobs(palette=("#00FF00",)), ("#D9D9D9",)),
    ],
    ids=["clean", "busy-top", "far-colour"],
)
def test_image_signals(case: str, knobs: ImageKnobs, palette: tuple[str, ...]) -> None:
    """Doc 12 V3 / #74: localize a busy third; #32: measure distance to actual colours."""
    from content_gen.pipelines.visuals.signals import CALM_BUSYNESS_MAX, compute_signals

    signals = compute_signals(
        asyncio.run(_png(knobs)), palette_hexes=palette, regions=_THIRDS, ocr_text=""
    )
    density = dict(signals.region_busyness)
    if case == "clean":
        assert signals.palette_distance < 5
        assert max(density["top"], density["bottom"]) <= CALM_BUSYNESS_MAX
    elif case == "busy-top":
        assert density["top"] > CALM_BUSYNESS_MAX >= density["bottom"]
    else:
        assert signals.palette_distance > 45


@pytest.mark.parametrize(("rgb", "lightness"), [((255, 255, 255), 100), ((0, 0, 0), 0)])
def test_lab_lightness(rgb: tuple[int, int, int], lightness: int) -> None:
    """#32 / #74: CIE76 compares Lab coordinates, with D65 white at L=100 and black at 0."""
    from content_gen.pipelines.visuals.signals import rgb_to_lab

    assert rgb_to_lab(rgb)[0] == pytest.approx(lightness, abs=0.5)


def test_invalid_png() -> None:
    """Doc 12 V3 / #74: undecodable bytes cannot produce usable image signals."""
    from content_gen.pipelines.visuals.signals import SignalError, decode

    with pytest.raises(SignalError):
        decode(b"nope")
