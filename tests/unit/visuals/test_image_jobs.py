"""Image job lifecycle and output guards (#73 / decision #25)."""

import asyncio
from dataclasses import replace

import pytest

from content_gen.adapters.fakes.image import FakeImageWorker, ImageKnobs
from content_gen.operations.runner import OperationCancelled
from content_gen.pipelines.visuals.image_jobs import (
    ImageJobFailed,
    ImageJobTimeout,
    ImageProvenance,
    derive_seeds,
    run_image_job,
)
from content_gen.ports.image import (
    GenerateImageRequest,
    ImageJob,
    ImageOutput,
    ImagePort,
    ImageWorkerUnavailable,
    MatteImageRequest,
    SegmentImageRequest,
    UpscaleImageRequest,
)

_GENERATE = GenerateImageRequest("r1", "Quiet landscape", (11, 22, 33), (), "images/")
_UPSCALE = UpscaleImageRequest("r2", "images/r1/11.png", "large/")
_OUTPUTS = tuple(
    ImageOutput(seed, f"images/{seed}.png", 216, 270, "worker", "v1", 20)
    for seed in _GENERATE.seeds
)


class ScriptedWorker:
    """ImagePort double for malformed outputs and an unavailable cancel endpoint."""

    def __init__(self, outputs: tuple[ImageOutput, ...], *, cancel_error: bool = False) -> None:
        self.outputs = outputs
        self.cancel_error = cancel_error
        self.cancelled = False

    async def generate(self, req: GenerateImageRequest) -> str:
        return "j1"

    async def upscale(self, req: UpscaleImageRequest) -> str:
        return "j1"

    async def segment(self, req: SegmentImageRequest) -> str:
        raise AssertionError("Unexpected segmentation job")

    async def matte(self, req: MatteImageRequest) -> str:
        raise AssertionError("Unexpected matting job")

    async def job(self, job_id: str) -> ImageJob:
        return ImageJob("succeeded", self.outputs)

    async def cancel(self, job_id: str) -> None:
        self.cancelled = True
        if self.cancel_error:
            raise ImageWorkerUnavailable("unavailable")


@pytest.mark.parametrize(
    "row",
    [
        "generate-ok",
        "upscale-ok",
        "worker-failed",
        "timeout",
        "cancel-before-submit",
        "cancel-mid-poll",
        "cancel-error-suppressed",
        "wrong-seeds",
        "wrong-prefix",
        "upscale-wrong-size",
        "derive-seeds",
    ],
)
def test_image_job_scenarios(row: str) -> None:
    """#73 / #25: bounded jobs, worker cancellation, request isolation and provenance."""
    if row == "derive-seeds":
        seeds = derive_seeds("r1", 4)
        assert len(seeds) == len(set(seeds)) == 4
        assert all(type(seed) is int and 0 <= seed < 2**31 for seed in seeds)
        assert seeds == derive_seeds("r1", 4)
        assert seeds != derive_seeds("r2", 4)
        return

    async def run() -> None:
        fake = FakeImageWorker(
            ImageKnobs(
                steps_until_done=100 if row == "timeout" else 2,
                fail="gpu oom" if row == "worker-failed" else None,
            )
        )
        port: ImagePort = fake
        submit: GenerateImageRequest | UpscaleImageRequest = _GENERATE
        if row == "upscale-ok":
            source = await fake.generate(_GENERATE)
            while (job := await fake.job(source)).status != "succeeded":
                pass
            submit = replace(_UPSCALE, source_key=job.outputs[0].s3_key)
        elif row == "wrong-seeds":
            port = ScriptedWorker(
                tuple(replace(output, seed=output.seed + 1) for output in _OUTPUTS)
            )
        elif row == "wrong-prefix":
            port = ScriptedWorker((replace(_OUTPUTS[0], s3_key="other/11.png"), *_OUTPUTS[1:]))
        elif row == "upscale-wrong-size":
            submit = _UPSCALE
            port = ScriptedWorker(
                (replace(_OUTPUTS[0], s3_key="large/one.png", width=1024, height=1280),)
            )
        elif row == "cancel-error-suppressed":
            port = ScriptedWorker((), cancel_error=True)

        checks = 0
        sleeps: list[float] = []
        now = 0.0

        async def check_cancelled() -> None:
            nonlocal checks
            checks += 1
            if (row == "cancel-before-submit" and checks == 1) or (
                row in {"cancel-mid-poll", "cancel-error-suppressed"} and checks == 2
            ):
                raise OperationCancelled

        async def sleep(delay: float) -> None:
            nonlocal now
            sleeps.append(delay)
            now += 1.0

        async def invoke() -> None:
            result = await run_image_job(
                port,
                submit,
                check_cancelled=check_cancelled,
                timeout_s=3.0,
                sleep=sleep,
                clock=lambda: now,
            )
            assert result.job_id == ("fake-image-2" if row == "upscale-ok" else "fake-image-1")
            assert len(result.outputs) == (1 if row == "upscale-ok" else 3)
            node = "image.upscale" if row == "upscale-ok" else "image.generate"
            assert result.provenance == tuple(
                ImageProvenance(node, out.model, out.model_version, out.seed, out.steps, out.s3_key)
                for out in result.outputs
            )
            if row == "generate-ok":
                assert tuple(record.seed for record in result.provenance) == _GENERATE.seeds
                assert sleeps == [1.0, 1.0]
            else:
                assert (result.outputs[0].width, result.outputs[0].height) == (1080, 1350)

        if row.startswith("cancel-"):
            with pytest.raises(OperationCancelled):
                await invoke()
            if row == "cancel-before-submit":
                assert fake.requests == []
            elif row == "cancel-mid-poll":
                assert (await fake.job("fake-image-1")).status == "cancelled"
            else:
                assert isinstance(port, ScriptedWorker)
                assert port.cancelled
        elif row == "timeout":
            with pytest.raises(ImageJobTimeout) as timeout:
                await invoke()
            assert timeout.value.job_id == "fake-image-1"
            assert (await fake.job(timeout.value.job_id)).status == "cancelled"
        elif row in {"worker-failed", "wrong-seeds", "wrong-prefix", "upscale-wrong-size"}:
            with pytest.raises(ImageJobFailed) as failed:
                await invoke()
            assert failed.value.job_id == ("fake-image-1" if row == "worker-failed" else "j1")
            assert failed.value.reason
            if row == "worker-failed":
                assert failed.value.reason == "gpu oom"
        else:
            await invoke()

    asyncio.run(run())
