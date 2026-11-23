"""Async image-worker HTTP adapter (decision #25); only storage keys cross this port."""

import logging
from dataclasses import asdict
from typing import Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from content_gen.ports.image import (
    GenerateImageRequest,
    ImageIdempotencyConflict,
    ImageJob,
    ImageOutput,
    ImagePort,
    ImageWorkerError,
    ImageWorkerProtocolError,
    ImageWorkerUnavailable,
    MatteImageRequest,
    SegmentImageRequest,
    UpscaleImageRequest,
)

logger = logging.getLogger(__name__)

__all__ = [
    "HttpImageWorker",
    "ImageIdempotencyConflict",
    "ImageWorkerError",
    "ImageWorkerProtocolError",
    "ImageWorkerUnavailable",
]


class _StrictBody(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _AcceptedBody(_StrictBody):
    job_id: str


class _OutputBody(_StrictBody):
    seed: int
    s3_key: str
    width: int
    height: int
    model: str
    model_version: str
    steps: int


class _JobBody(_StrictBody):
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    outputs: list[_OutputBody]
    error: str | None = None


def _parse[Body: BaseModel](response: httpx.Response, schema: type[Body]) -> Body:
    try:
        return schema.model_validate_json(response.content)
    except ValidationError:
        # Validation diagnostics may contain an echoed credential. Do not retain them.
        raise ImageWorkerProtocolError("Malformed image-worker response") from None


class HttpImageWorker:
    """ImagePort client with explicit ownership of its optional HTTP connection pool."""

    def __init__(
        self,
        base_url: str,
        *,
        auth_token: str | None = None,
        timeout_s: float = 10.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {auth_token}"} if auth_token is not None else {}
        self._timeout_s = timeout_s
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient()

    async def _request(
        self,
        method: str,
        path: str,
        expected_status: int,
        *,
        node: str,
        body: dict[str, object] | None = None,
    ) -> httpx.Response:
        status: int | None = None
        try:
            try:
                response = await self._client.request(
                    method,
                    f"{self._base_url}{path}",
                    headers=self._headers,
                    json=body,
                    timeout=self._timeout_s,
                )
            except httpx.RequestError:
                raise ImageWorkerUnavailable("Image worker transport unavailable") from None
            status = response.status_code
            if status == 409:
                raise ImageIdempotencyConflict("Image worker request ID conflict")
            if status == 429 or 500 <= status < 600:
                raise ImageWorkerUnavailable("Image worker unavailable")
            if status != expected_status:
                raise ImageWorkerProtocolError("Unexpected image-worker HTTP status")
            return response
        finally:
            # Never log URLs, headers, payloads or unsanitized transport diagnostics.
            logger.info("image_worker_call", extra={"node": node, "http_status": status})

    async def generate(self, req: GenerateImageRequest) -> str:
        body: dict[str, object] = {
            "request_id": req.request_id,
            "prompt": req.prompt,
            "aspect": req.aspect,
            "seeds": list(req.seeds),
            "palette_hint": list(req.palette_hint),
            "output_prefix": req.output_prefix,
        }
        if req.reference_image_keys is not None:
            body["reference_image_keys"] = list(req.reference_image_keys)
        response = await self._request(
            "POST", "/v1/images/generate", 202, node="image.generate", body=body
        )
        return _parse(response, _AcceptedBody).job_id

    async def upscale(self, req: UpscaleImageRequest) -> str:
        response = await self._request(
            "POST", "/v1/images/upscale", 202, node="image.upscale", body=asdict(req)
        )
        return _parse(response, _AcceptedBody).job_id

    async def segment(self, req: SegmentImageRequest) -> str:
        response = await self._request(
            "POST", "/v1/images/segment", 202, node="image.segment", body=asdict(req)
        )
        return _parse(response, _AcceptedBody).job_id

    async def matte(self, req: MatteImageRequest) -> str:
        response = await self._request(
            "POST", "/v1/images/matte", 202, node="image.matte", body=asdict(req)
        )
        return _parse(response, _AcceptedBody).job_id

    async def job(self, job_id: str) -> ImageJob:
        response = await self._request(
            "GET", f"/v1/images/jobs/{quote(job_id, safe='')}", 200, node="image.job"
        )
        body = _parse(response, _JobBody)
        return ImageJob(
            status=body.status,
            outputs=tuple(
                ImageOutput(
                    seed=output.seed,
                    s3_key=output.s3_key,
                    width=output.width,
                    height=output.height,
                    model=output.model,
                    model_version=output.model_version,
                    steps=output.steps,
                )
                for output in body.outputs
            ),
            error=body.error,
        )

    async def cancel(self, job_id: str) -> None:
        response = await self._request(
            "POST", f"/v1/images/jobs/{quote(job_id, safe='')}/cancel", 204, node="image.cancel"
        )
        if response.content:
            raise ImageWorkerProtocolError("Unexpected image-worker cancellation body")

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


_: type[ImagePort] = HttpImageWorker
