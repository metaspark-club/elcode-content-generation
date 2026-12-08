"""Compose the service pipelines for explicit live evaluation."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from content_gen.adapters.fakes import ApproxFontMetrics, FakeOcr
from content_gen.adapters.fakes.image import FakeImageWorker
from content_gen.adapters.real.image_worker import HttpImageWorker
from content_gen.adapters.real.local_object_store import EncodedLocalObjectStore, LocalObjectStore
from content_gen.adapters.real.openai_compat import ModelPorts, build_model_ports
from content_gen.adapters.real.s3_object_store import S3ObjectStore
from content_gen.adapters.real.sovereign_image import SovereignImageClient
from content_gen.adapters.real.split_image import SplitImagePort
from content_gen.contracts.shared import CONTENT_OPERATIONS
from content_gen.operations.generate_captions import (
    CaptionOperationDeps,
    make_generate_captions_pipeline,
)
from content_gen.operations.interpret_feedback import make_interpret_feedback_pipeline
from content_gen.operations.runner import Pipeline
from content_gen.operations.visual_operations import (
    make_generate_visual_draft_pipeline,
    make_regenerate_background_pipeline,
    make_remove_background_pipeline,
)
from content_gen.pipelines.clarify import ModelDeps, make_clarify_pipeline
from content_gen.pipelines.rewrite_field import RewriteDeps, make_rewrite_caption_field_pipeline
from content_gen.pipelines.visuals.state import VisualGraphDeps
from content_gen.ports.asset_locator import AssetLocatorPort, NoAssetLocator
from content_gen.ports.image import ImageJob, ImagePort
from content_gen.ports.model import ModelPort, VisionModelPort
from content_gen.ports.object_store import ObjectWriterPort
from content_gen.ports.registry import ModelRegistry, ModelRegistryError
from content_gen.prompts.registry import (
    DEFAULT_LIBRARY_DIR,
    DEFAULT_LOCK_PATH,
    DEFAULT_SCHEMAS_DIR,
    PromptRegistry,
)


class ImageEndpointConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    base_url: str
    timeout_s: float = Field(gt=0, allow_inf_nan=False)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        url = urlsplit(value)
        _ = url.port
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Image base_url must be an HTTP(S) URL without credentials or a query")
        return value


class ImageModelConfig(ImageEndpointConfig):
    api_key_env: str = Field(pattern=r"^[A-Za-z_][A-Za-z_0-9]*$")
    model: str = Field(pattern=r"\S")
    size: str = Field(pattern=r"^[1-9][0-9]*x[1-9][0-9]*$")
    supports_seed: bool
    supports_references: bool


class ImageWorkerConfig(ImageEndpointConfig):
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z_0-9]*$")


@cache
def load_default_prompts() -> PromptRegistry:
    return PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR, DEFAULT_LOCK_PATH)


def _image_api_key(
    config: ImageModelConfig | ImageWorkerConfig | None, env: Mapping[str, str]
) -> str:
    if config is None or (key := config.api_key_env) is None:
        return ""
    value = env.get(key, "")
    if not value.strip():
        raise ModelRegistryError(f"Set {key} to configure image authentication")
    return value


class _StoredFakeImageWorker(FakeImageWorker):
    """Expose generated fake objects to the same reader the real vision port uses."""

    def __init__(self, store: ObjectWriterPort) -> None:
        super().__init__()
        self._store = store
        self._stored_jobs: set[str] = set()

    async def job(self, job_id: str) -> ImageJob:
        job = await super().job(job_id)
        if job.status == "succeeded" and job_id not in self._stored_jobs:
            for output in job.outputs:
                await self._store.put(output.s3_key, self.read(output.s3_key), "image/png")
            self._stored_jobs.add(job_id)
        return job


@dataclass(slots=True)
class LivePipelines:
    pipelines: dict[str, Pipeline]
    _models: ModelPorts
    _hosted_image: SovereignImageClient | None
    _image_worker: HttpImageWorker | None

    async def aclose(self) -> None:
        try:
            try:
                if self._hosted_image is not None:
                    await self._hosted_image.aclose()
            finally:
                if self._image_worker is not None:
                    await self._image_worker.aclose()
        finally:
            await self._models.aclose()


def build_live_pipelines(
    registry: ModelRegistry,
    *,
    env: Mapping[str, str],
    workdir: Path,
    image: ImageModelConfig | None,
    image_worker: ImageWorkerConfig | None = None,
    objects_dir: Path | None = None,
    object_store: S3ObjectStore | None = None,
    asset_locator: AssetLocatorPort | None = None,
    client: httpx.AsyncClient | None = None,
    wrap_model: Callable[[ModelPort], ModelPort] | None = None,
    wrap_vision: Callable[[VisionModelPort], VisionModelPort] | None = None,
) -> LivePipelines:
    """Build the live pipelines without starting any I/O with model providers."""
    if not any(endpoint.kind == "embedding" for endpoint in registry.endpoints.values()):
        raise ModelRegistryError("Live pipelines require an embedding endpoint")
    if (
        image_worker is not None
        and object_store is None
        and (objects_dir is None or not objects_dir.is_dir())
    ):
        raise ValueError("The image worker requires an existing shared object directory")
    hosted_key = _image_api_key(image, env)
    worker_key = _image_api_key(image_worker, env)

    prompts = load_default_prompts()
    store = object_store or EncodedLocalObjectStore(
        LocalObjectStore(objects_dir or workdir / "objects")
    )
    ports = build_model_ports(registry, env=env, store=store, client=client)
    assert ports.embedder is not None
    model = ports.text if wrap_model is None else wrap_model(ports.text)
    vision = ports.vision if wrap_vision is None else wrap_vision(ports.vision)
    hosted: SovereignImageClient | None = None
    worker: HttpImageWorker | None = None
    if image_worker is not None:
        worker = HttpImageWorker(
            image_worker.base_url,
            auth_token=worker_key or None,
            timeout_s=image_worker.timeout_s,
            client=client,
        )
    if image is not None:
        hosted = SovereignImageClient(
            image.base_url,
            api_key=hosted_key,
            model=image.model,
            size=image.size,
            supports_seed=image.supports_seed,
            supports_references=image.supports_references,
            timeout_s=image.timeout_s,
            reader=store,
            writer=store,
            client=client,
            # The comparison transport meters each seed before dispatching the next.
            parallel_seeds=client is None,
        )
    image_port: ImagePort = (
        SplitImagePort(hosted, worker)
        if hosted is not None and worker is not None
        else hosted or worker or _StoredFakeImageWorker(store)
    )
    model_deps = ModelDeps(model=model, prompts=prompts, models=registry)
    visual_deps = VisualGraphDeps(
        model=model,
        vision=vision,
        image=image_port,
        store=store,
        ocr=FakeOcr(),
        metrics=ApproxFontMetrics(),
        asset_locator=NoAssetLocator() if asset_locator is None else asset_locator,
        prompts=prompts,
        models=registry,
        cutout_enabled=worker is not None,
    )
    pipelines = {
        "content.generate_captions": make_generate_captions_pipeline(
            CaptionOperationDeps(
                model=model, prompts=prompts, models=registry, embedder=ports.embedder
            )
        ),
        "content.rewrite_caption_field": make_rewrite_caption_field_pipeline(
            RewriteDeps(model=model, prompts=prompts, models=registry, embedder=ports.embedder)
        ),
        "content.clarify": make_clarify_pipeline(model_deps),
        "content.generate_visual_draft": make_generate_visual_draft_pipeline(visual_deps),
        "content.regenerate_background": make_regenerate_background_pipeline(visual_deps),
        "content.remove_background": make_remove_background_pipeline(visual_deps),
        "content.interpret_feedback": make_interpret_feedback_pipeline(model_deps),
    }
    if pipelines.keys() != CONTENT_OPERATIONS:
        raise RuntimeError("Live pipeline wiring must cover every content operation")
    return LivePipelines(pipelines, ports, hosted, worker)
