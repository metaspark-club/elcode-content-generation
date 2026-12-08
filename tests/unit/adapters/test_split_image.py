"""Background and cutout job IDs can collide across image backends."""

import asyncio

from content_gen.adapters.fakes.image import FakeImageWorker
from content_gen.adapters.real.split_image import SplitImagePort
from content_gen.ports.image import (
    GenerateImageRequest,
    MatteImageRequest,
    SegmentImageRequest,
    SubjectBox,
    UpscaleImageRequest,
)


def test_routes_image_jobs_with_colliding_backend_ids() -> None:
    """Dual image configuration routes all submissions, polls and cancellations."""

    async def run() -> None:
        hosted = FakeImageWorker()
        cutout = FakeImageWorker()
        images = SplitImagePort(hosted, cutout)
        background = await images.generate(GenerateImageRequest("gen", "prompt", (1, 2), (), "bg"))
        generated = await images.job(background)
        assert [output.seed for output in generated.outputs] == [1, 2]
        source = generated.outputs[0].s3_key
        cutout.objects[source] = hosted.read(source)

        coarse = await images.segment(
            SegmentImageRequest("seg", source, SubjectBox(0, 0, 1, 1), "seg")
        )
        assert background != coarse
        (mask,) = (await images.job(coarse)).outputs
        assert mask.s3_key.startswith("seg/")

        upscale = await images.upscale(UpscaleImageRequest("up", source, "up"))
        matte = await images.matte(MatteImageRequest("matte", source, mask.s3_key, "matte"))
        assert upscale != matte
        await images.cancel(upscale)
        assert (await images.job(upscale)).status == "cancelled"
        (alpha,) = (await images.job(matte)).outputs
        assert alpha.s3_key.startswith("matte/")

    asyncio.run(run())
