"""Operation-local inputs, progress and model-call scopes for the visual flows (#78)."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal, Protocol, Self, cast

from content_gen.operations.models import ErrorCode
from content_gen.operations.provenance import RecordingModelPort, RecordingVisionModelPort
from content_gen.operations.retry import RetryingModelPort
from content_gen.operations.runner import StageContext
from content_gen.ports.asset_locator import AssetLocatorPort
from content_gen.ports.font_metrics import FontMetricsPort
from content_gen.ports.image import ImageOutput, ImagePort, ImageRequest
from content_gen.ports.model import (
    ChatMessage,
    ImageInput,
    ModelCall,
    ModelPort,
    ModelResponse,
    VisionModelPort,
)
from content_gen.ports.object_store import ObjectStorePort
from content_gen.ports.ocr import OcrPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping, records, strings
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import StructuredOutputError, StructuredResult

from .image_jobs import run_image_job

BackgroundMode = Literal["generate", "asset", "solid"]


@dataclass(frozen=True)
class VisualGraphDeps:
    model: ModelPort
    vision: VisionModelPort
    image: ImagePort
    store: ObjectStorePort
    ocr: OcrPort
    metrics: FontMetricsPort
    prompts: PromptRegistry
    models: ModelRegistry
    asset_locator: AssetLocatorPort
    image_timeout_s: float = 120.0
    poll_interval_s: float = 1.0
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    cutout_enabled: bool = True


@dataclass(frozen=True)
class VisualDraftRequest:
    post_id: str
    caption: str
    fact_ids: tuple[str, ...]
    brief: Mapping[str, object]
    campaign_id: str | None
    template_preference: str | None
    background_mode: BackgroundMode
    selected_asset_ids: tuple[str, ...]
    language: str

    @classmethod
    def from_input(cls, data: Mapping[str, object]) -> Self:
        caption = mapping(data["approved_caption"])
        return cls(
            post_id=str(caption["post_id"]),
            caption=str(caption["caption"]),
            fact_ids=tuple(str(row["fact_id"]) for row in records(caption["claims_used"])),
            brief=mapping(data["brief"]),
            campaign_id=cast(str | None, data["campaign_id"]),
            template_preference=cast(str | None, data["template_preference"]),
            background_mode=cast(BackgroundMode, data["background_mode"]),
            selected_asset_ids=tuple(strings(data["selected_asset_ids"])),
            language=str(data["language"]),
        )


@dataclass(frozen=True)
class RegenerateRequest:
    document: Mapping[str, object]
    constraint: str
    language: str


@dataclass(frozen=True)
class VisualResult:
    output: dict[str, object]
    warnings: tuple[str, ...] = ()
    needs_input: tuple[str, ...] = ()
    injection_suspected: bool = False


class VisualInputError(ValueError):
    code = ErrorCode.INVALID_REQUEST


class VisualOutputError(ValueError):
    code = ErrorCode.INVALID_OUTPUT


class _Validated(Protocol):
    @property
    def attempts(self) -> int: ...


class _VisionCall:
    def __init__(self, inner: VisionModelPort, sleep: Callable[[float], Awaitable[None]]) -> None:
        self._inner = inner
        self._sleep = sleep
        self.attempts = 0

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        images: Sequence[ImageInput],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        self.attempts += 1
        model = RetryingModelPort(_BoundVision(self._inner, images), sleep=self._sleep)
        return await model.chat(call, messages, json_schema)


@dataclass(frozen=True)
class _BoundVision:
    inner: VisionModelPort
    images: Sequence[ImageInput]

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        return await self.inner.chat(call, messages, self.images, json_schema)


@dataclass
class VisualRun:
    operation_id: str
    brand_id: str
    snapshot: Mapping[str, object]
    deps: VisualGraphDeps
    ctx: StageContext
    stages: tuple[str, ...]
    _done: int = 0
    _stage_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def stage(self, name: str) -> None:
        async with self._stage_lock:
            self._done = max(self._done, self.stages.index(name) + 1)
            await self.ctx.stage(name, self._done, len(self.stages))

    async def checkpoint(self) -> None:
        await self.ctx.checkpoint()

    async def image_job(self, request: ImageRequest) -> tuple[ImageOutput, ...]:
        return (
            await run_image_job(
                self.deps.image,
                request,
                check_cancelled=self.checkpoint,
                timeout_s=self.deps.image_timeout_s,
                poll_interval_s=self.deps.poll_interval_s,
                sleep=self.deps.sleep,
            )
        ).outputs

    @asynccontextmanager
    async def _logical_call(self, node: str) -> AsyncIterator[None]:
        recorder = self.ctx.provenance
        async with recorder.logical_call():
            try:
                yield
            except Exception as exc:
                error = exc if isinstance(exc, StructuredOutputError) else exc.__cause__
                if isinstance(error, StructuredOutputError):
                    recorder.record_validation(node, error)
                raise

    def _record_validation(self, node: str, attempts: int, valid: bool = True) -> None:
        if attempts:
            result = (
                StructuredResult({}, attempts, (), ())
                if valid
                else StructuredOutputError([], attempts, ())
            )
            self.ctx.provenance.record_validation(node, result)

    async def model_call[T: _Validated](
        self, node: str, invoke: Callable[[ModelPort], Awaitable[T]]
    ) -> T:
        model = RetryingModelPort(
            RecordingModelPort(
                self.deps.model, self.ctx.provenance, node=node, checkpoint=self.ctx.checkpoint
            ),
            sleep=self.deps.sleep,
        )
        async with self._logical_call(node):
            result = await invoke(model)
            self._record_validation(node, result.attempts)
        return result

    async def vision_call[T](
        self,
        node: str,
        invoke: Callable[[VisionModelPort], Awaitable[T]],
        *,
        valid: Callable[[T], bool] | None = None,
    ) -> T:
        vision = _VisionCall(
            RecordingVisionModelPort(
                self.deps.vision, self.ctx.provenance, node=node, checkpoint=self.ctx.checkpoint
            ),
            self.deps.sleep,
        )
        async with self._logical_call(node):
            result = await invoke(vision)
            self._record_validation(node, vision.attempts, valid is None or valid(result))
        return result
