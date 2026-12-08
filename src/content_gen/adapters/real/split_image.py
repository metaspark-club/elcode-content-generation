"""Route background and subject jobs to their respective image backends."""

from content_gen.ports.image import (
    GenerateImageRequest,
    ImageJob,
    ImagePort,
    ImageWorkerProtocolError,
    MatteImageRequest,
    SegmentImageRequest,
    UpscaleImageRequest,
)


class SplitImagePort:
    def __init__(self, hosted: ImagePort, cutout: ImagePort) -> None:
        self._hosted = hosted
        self._cutout = cutout

    async def generate(self, req: GenerateImageRequest) -> str:
        return f"hosted:{await self._hosted.generate(req)}"

    async def upscale(self, req: UpscaleImageRequest) -> str:
        return f"hosted:{await self._hosted.upscale(req)}"

    async def segment(self, req: SegmentImageRequest) -> str:
        return f"cutout:{await self._cutout.segment(req)}"

    async def matte(self, req: MatteImageRequest) -> str:
        return f"cutout:{await self._cutout.matte(req)}"

    def _route(self, job_id: str) -> tuple[ImagePort, str]:
        route, _, backend_id = job_id.partition(":")
        if backend_id:
            if route == "hosted":
                return self._hosted, backend_id
            if route == "cutout":
                return self._cutout, backend_id
        raise ImageWorkerProtocolError("Unknown image job")

    async def job(self, job_id: str) -> ImageJob:
        backend, backend_id = self._route(job_id)
        return await backend.job(backend_id)

    async def cancel(self, job_id: str) -> None:
        backend, backend_id = self._route(job_id)
        await backend.cancel(backend_id)
