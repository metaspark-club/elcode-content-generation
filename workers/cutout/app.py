"""The cutout worker's asynchronous image job API."""

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from hmac import compare_digest
from io import BytesIO
from pathlib import Path
from typing import Annotated, Literal, Protocol
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from content_gen.adapters.real.local_object_store import EncodedLocalObjectStore, LocalObjectStore
from content_gen.adapters.real.s3_object_store import S3ObjectStore
from content_gen.ports.image import SubjectBox
from content_gen.ports.object_store import ObjectStorePort, ObjectWriterPort

from .masks import MaskError, Segmenter, alpha_mask, coarse_mask, open_source
from .model import load_segmenter

logger = logging.getLogger(__name__)
_bearer = HTTPBearer(auto_error=False)
Nonempty = Annotated[str, StringConstraints(pattern=r"\S")]


class _StrictBody(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class _Box(_StrictBody):
    x: float
    y: float
    w: float
    h: float

    @model_validator(mode="after")
    def validate_box(self) -> "_Box":
        self.rectangle()
        return self

    def rectangle(self) -> SubjectBox:
        return SubjectBox(self.x, self.y, self.w, self.h)


class _MaskRequest(_StrictBody):
    request_id: Nonempty
    source_key: Nonempty
    output_prefix: Nonempty


class _SegmentRequest(_MaskRequest):
    box: _Box = _Box(x=0.0, y=0.0, w=1.0, h=1.0)


class _MatteRequest(_MaskRequest):
    mask_key: Nonempty


class _Accepted(_StrictBody):
    job_id: str


class _Output(_StrictBody):
    seed: int = 0
    s3_key: str
    width: int
    height: int
    model: str = "birefnet"
    model_version: str
    steps: int


class _Job(_StrictBody):
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    outputs: list[_Output] = Field(default_factory=list)
    error: str | None = None


type CutoutRequest = _SegmentRequest | _MatteRequest


class MaskStore(ObjectStorePort, ObjectWriterPort, Protocol):
    pass


@dataclass(slots=True)
class _JobState:
    job_id: str
    request: CutoutRequest
    result: _Job = field(default_factory=lambda: _Job(status="queued"))

    @property
    def cancelled(self) -> bool:
        return self.result.status == "cancelled"

    def cancel(self) -> None:
        if self.result.status in {"queued", "running"}:
            self.result = _Job(status="cancelled")


def _render(
    request: CutoutRequest, segment: Segmenter, photo: bytes, mask: bytes | None
) -> tuple[bytes, int, int]:
    source = open_source(photo)
    if isinstance(request, _SegmentRequest):
        result = coarse_mask(source, request.box.rectangle(), segment)
    else:
        assert mask is not None
        result = alpha_mask(source, mask)
    with BytesIO() as buffer:
        result.save(buffer, format="PNG")
        return buffer.getvalue(), result.width, result.height


class _Jobs:
    def __init__(self, store: MaskStore, segment: Segmenter, model_version: str) -> None:
        self._store = store
        self._segment = segment
        self._model_version = model_version
        self._queue: asyncio.Queue[_JobState | None] = asyncio.Queue()
        self._by_request: dict[str, _JobState] = {}
        self.by_id: dict[str, _JobState] = {}

    def submit(self, request: CutoutRequest) -> _Accepted | JSONResponse:
        existing = self._by_request.get(request.request_id)
        if existing is not None:
            if existing.request != request:
                return JSONResponse(status_code=409, content={"error": "idempotency_conflict"})
            return _Accepted(job_id=existing.job_id)
        state = _JobState(uuid4().hex, request)
        self._by_request[request.request_id] = state
        self.by_id[state.job_id] = state
        self._queue.put_nowait(state)
        return _Accepted(job_id=state.job_id)

    async def run(self) -> None:
        while (state := await self._queue.get()) is not None:
            if state.result.status == "queued":
                await self._process(state)

    def stop(self) -> None:
        for state in self.by_id.values():
            state.cancel()
        self._queue.put_nowait(None)

    async def _process(self, state: _JobState) -> None:
        state.result = _Job(status="running")
        request = state.request
        try:
            photo = await self._store.get(request.source_key)
            if state.cancelled:
                return
            mask = (
                await self._store.get(request.mask_key)
                if isinstance(request, _MatteRequest)
                else None
            )
            if state.cancelled:
                return
            data, width, height = await asyncio.to_thread(
                _render, request, self._segment, photo, mask
            )
            if state.cancelled:
                return
            key = f"{request.output_prefix.rstrip('/')}/{state.job_id}.png"
            await self._store.put(key, data, "image/png")
            result = _Job(
                status="succeeded",
                outputs=[
                    _Output(
                        s3_key=key,
                        width=width,
                        height=height,
                        model_version=self._model_version,
                        steps=int(isinstance(request, _SegmentRequest)),
                    )
                ],
            )
        except MaskError as exc:
            result = _Job(status="failed", error=str(exc))
        except Exception as exc:
            logger.warning("Cutout job failed (%s)", type(exc).__name__)
            result = _Job(status="failed", error="Image could not be processed")
        if not state.cancelled:
            state.result = result


def make_app(
    store: MaskStore,
    segment: Segmenter,
    *,
    auth_token: str | None = None,
    model_version: str = "local",
    close_store: Callable[[], Awaitable[None]] | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.cutout_jobs = jobs = _Jobs(store, segment, model_version)
        worker = asyncio.create_task(jobs.run())
        try:
            yield
        finally:
            jobs.stop()
            try:
                await worker
            finally:
                if close_store is not None:
                    await close_store()

    app = FastAPI(title="ELCODE Cutout Worker", lifespan=lifespan)

    def authorize(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    ) -> None:
        if auth_token is not None and (
            credentials is None
            or not compare_digest(credentials.credentials.encode(), auth_token.encode())
        ):
            raise HTTPException(status_code=401, headers={"WWW-Authenticate": "Bearer"})

    def jobs() -> _Jobs:
        queue: _Jobs = app.state.cutout_jobs
        return queue

    def job_state(job_id: str) -> _JobState:
        state = jobs().by_id.get(job_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Unknown image job")
        return state

    router = APIRouter(prefix="/v1/images", dependencies=[Depends(authorize)])

    @router.post("/segment", status_code=202, response_model=_Accepted)
    async def submit_segment(request: _SegmentRequest) -> _Accepted | JSONResponse:
        return jobs().submit(request)

    @router.post("/matte", status_code=202, response_model=_Accepted)
    async def submit_matte(request: _MatteRequest) -> _Accepted | JSONResponse:
        return jobs().submit(request)

    @router.get("/jobs/{job_id}")
    async def get_job(job_id: str) -> _Job:
        return job_state(job_id).result

    @router.post("/jobs/{job_id}/cancel", status_code=204)
    async def cancel_job(job_id: str) -> Response:
        job_state(job_id).cancel()
        return Response(status_code=204)

    app.include_router(router)
    return app


def create_app() -> FastAPI:
    model_dir = os.environ.get("CUTOUT_MODEL_DIR", "")
    if not model_dir.strip():
        raise RuntimeError("Set CUTOUT_MODEL_DIR to the local BiRefNet model directory")
    backend = os.environ.get("CONTENT_GEN_OBJECTS_BACKEND", "local")
    store: MaskStore
    close_store = None
    if backend == "s3":
        s3 = S3ObjectStore.from_env(
            os.environ.get("CONTENT_GEN_OBJECTS_BUCKET", ""),
            os.environ.get("CONTENT_GEN_OBJECTS_REGION", ""),
            os.environ.get("CONTENT_GEN_OBJECTS_ENDPOINT"),
            os.environ,
        )
        store, close_store = s3, s3.aclose
    elif backend == "local":
        root = Path(os.environ.get("CONTENT_GEN_OBJECTS_DIR", "var/objects"))
        if not root.is_dir():
            raise RuntimeError("CONTENT_GEN_OBJECTS_DIR must be an existing shared directory")
        store = EncodedLocalObjectStore(LocalObjectStore(root))
    else:
        raise RuntimeError("CONTENT_GEN_OBJECTS_BACKEND must be local or s3")
    return make_app(
        store,
        load_segmenter(Path(model_dir)),
        auth_token=os.environ.get("IMAGE_WORKER_API_KEY") or None,
        model_version=os.environ.get("CUTOUT_MODEL_VERSION", "").strip() or "local",
        close_store=close_store,
    )
