"""FastAPI application factory. Run with ``uvicorn --factory content_gen.main:create_app``.

The app is built on demand (no import-time instance) so a missing service secret fails
at startup, not on import."""

import asyncio
import logging
import os
import tomllib
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, Request, Response
from sqlalchemy import Engine, create_engine
from starlette.middleware.base import RequestResponseEndpoint

from content_gen import __version__
from content_gen.adapters.real.s3_object_store import S3ObjectStore
from content_gen.api.auth import (
    ServiceAuthenticationError,
    SharedSecretAuthenticator,
    require_service_auth,
    service_auth_error_response,
)
from content_gen.api.errors import register_exception_handlers
from content_gen.api.health import Readiness, ReadyModel
from content_gen.api.health import router as health_router
from content_gen.api.operations import v1_router
from content_gen.config import Settings, get_settings
from content_gen.contracts.shared import CONTENT_OPERATIONS
from content_gen.logging import configure_logging
from content_gen.operations.executor import Executor, ExecutorFactory
from content_gen.operations.models import OperationRecord, TerminalOutcome
from content_gen.operations.provenance import InMemoryProvenanceSink, ProvenanceSink
from content_gen.operations.runner import (
    DEFAULT_TIMEOUTS,
    OperationRunner,
    Pipeline,
    RunnerConfig,
    StageContext,
)
from content_gen.operations.store import InMemoryOperationStore, OperationStore
from content_gen.operations.stubs import run_stub
from content_gen.persistence import PostgresOperationStore, upgrade_database
from content_gen.persistence.provenance import PostgresProvenanceSink
from content_gen.ports.asset_locator import NoAssetLocator
from content_gen.ports.registry import ModelRegistry, ModelRegistryError
from content_gen.wiring import (
    ImageModelConfig,
    ImageWorkerConfig,
    LivePipelines,
    build_live_pipelines,
    load_default_prompts,
)


async def _stub_pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
    await ctx.stage("stub", 1, 1)
    return await asyncio.to_thread(run_stub, record)


def _load_models(path: Path) -> ModelRegistry:
    try:
        models = ModelRegistry.from_toml(path)
        if not any(endpoint.kind == "embedding" for endpoint in models.endpoints.values()):
            raise ModelRegistryError("Live pipelines require an embedding endpoint")
        prompts = load_default_prompts()
        for ref in prompts.refs():
            models.resolve_call(prompts.resolve(ref))
    except (ModelRegistryError, ValueError):
        raise RuntimeError(f"Invalid or unreadable CONTENT_GEN_MODELS_CONFIG file {path}") from None
    return models


def _load_image(path: Path) -> ImageModelConfig:
    try:
        with path.open("rb") as config_file:
            config = tomllib.load(config_file)
        if config.keys() != {"image"}:
            raise ValueError("Expected a single image table")
        return ImageModelConfig.model_validate(config["image"])
    except (OSError, ValueError):
        raise RuntimeError(f"Invalid or unreadable CONTENT_GEN_IMAGE_CONFIG file {path}") from None


def _load_image_worker(path: Path) -> ImageWorkerConfig:
    try:
        with path.open("rb") as config_file:
            return ImageWorkerConfig.model_validate(tomllib.load(config_file))
    except (OSError, ValueError):
        raise RuntimeError(
            f"Invalid or unreadable CONTENT_GEN_IMAGE_WORKER_CONFIG file {path}"
        ) from None


def create_app(
    settings: Settings | None = None,
    *,
    store: OperationStore | None = None,
    executor_factory: ExecutorFactory | None = None,
    pipelines: Mapping[str, Pipeline] | None = None,
    provenance_sink: ProvenanceSink | None = None,
    operation_timeouts: Mapping[str, float] | None = None,
    image_seed_keys: Mapping[str, str] | None = None,
) -> FastAPI:
    configure_logging()
    settings = settings if settings is not None else get_settings()
    if settings.auth_disabled and settings.environment != "local":
        raise RuntimeError("auth_disabled is permitted only in environment=local")
    if settings.service_secret is None and not settings.auth_disabled:
        if settings.service_secret_previous is not None:
            raise RuntimeError(
                "service_secret_previous requires a current service_secret when auth is enabled"
            )
        raise RuntimeError("service_secret must be configured to enable service authentication")
    for name, secret in (
        ("service_secret", settings.service_secret),
        ("service_secret_previous", settings.service_secret_previous),
    ):
        if secret is not None:
            value = secret.get_secret_value()
            if len(value) < 32:
                raise RuntimeError(f"{name} must contain at least 32 characters")
            if any(character.isspace() for character in value):
                raise RuntimeError(f"{name} must not contain whitespace")
    if settings.auth_disabled:
        logging.getLogger(__name__).warning("auth disabled")

    models: ModelRegistry | None = None
    image: ImageModelConfig | None = None
    image_worker: ImageWorkerConfig | None = None
    if settings.pipeline_backend == "live" and pipelines is None and executor_factory is None:
        if settings.models_config is None:
            raise RuntimeError("Set CONTENT_GEN_MODELS_CONFIG to enable the live backend")
        if settings.image_config is not None and settings.image_worker_config is not None:
            raise RuntimeError(
                "Set either CONTENT_GEN_IMAGE_CONFIG or CONTENT_GEN_IMAGE_WORKER_CONFIG"
            )
        if settings.image_worker_config is not None:
            if settings.objects_backend == "local" and not settings.objects_dir.is_dir():
                raise RuntimeError("CONTENT_GEN_OBJECTS_DIR must be an existing shared directory")
            image_worker = _load_image_worker(settings.image_worker_config)
        elif settings.objects_backend == "local" and settings.objects_dir.name != "objects":
            raise RuntimeError("CONTENT_GEN_OBJECTS_DIR must name a directory called objects")
        models = _load_models(settings.models_config)
        if settings.image_config is not None:
            image = _load_image(settings.image_config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        live: LivePipelines | None = None
        postgres: PostgresOperationStore | None = None
        runner: OperationRunner | None = None
        provenance_engine: Engine | None = None
        object_store: S3ObjectStore | None = None
        try:
            if settings.objects_backend == "s3":
                object_store = await asyncio.to_thread(
                    S3ObjectStore.from_env,
                    settings.objects_bucket,
                    settings.objects_region,
                    settings.objects_endpoint,
                    os.environ,
                )
            if models is not None:
                live = build_live_pipelines(
                    models,
                    env=os.environ,
                    workdir=settings.objects_dir.parent,
                    image=image,
                    image_worker=image_worker,
                    objects_dir=settings.objects_dir if image_worker is not None else None,
                    object_store=object_store,
                    asset_locator=NoAssetLocator(),
                )

            operation_store = store
            if operation_store is None:
                if settings.store_backend == "postgres":
                    await asyncio.to_thread(upgrade_database, settings.database_url)
                    postgres = PostgresOperationStore.from_url(settings.database_url)
                    operation_store = postgres
                else:
                    operation_store = InMemoryOperationStore()
            app.state.operation_store = operation_store

            if executor_factory is None:
                sink: ProvenanceSink
                if provenance_sink is not None:
                    sink = provenance_sink
                elif settings.store_backend == "postgres":
                    provenance_engine = create_engine(
                        settings.database_url,
                        pool_pre_ping=True,
                        hide_parameters=True,
                        connect_args={"options": "-c lock_timeout=5000 -c statement_timeout=15000"},
                    )
                    sink = PostgresProvenanceSink(provenance_engine)
                else:
                    sink = InMemoryProvenanceSink()
                runner_pipelines: dict[str, Pipeline] = dict.fromkeys(
                    CONTENT_OPERATIONS, _stub_pipeline
                )
                if live is not None:
                    runner_pipelines.update(live.pipelines)
                elif pipelines is not None:
                    runner_pipelines.update(pipelines)
                operation_runner = OperationRunner(
                    operation_store,
                    runner_pipelines,
                    RunnerConfig(
                        workers=settings.runner_workers,
                        timeouts={
                            **DEFAULT_TIMEOUTS,
                            "content.generate_captions": settings.caption_timeout_s,
                        }
                        if operation_timeouts is None
                        else operation_timeouts,
                    ),
                    provenance_sink=sink,
                    # In-process evals can pin seed derivation for preassigned request IDs.
                    image_seed_keys=image_seed_keys,
                )
                runner = operation_runner

                def create_executor(store: OperationStore, tasks: BackgroundTasks) -> Executor:
                    return operation_runner

                app.state.executor_factory = create_executor
                await runner.start()
                await runner.recover()
            else:
                app.state.executor_factory = executor_factory
            yield
        finally:
            try:
                try:
                    if runner is not None:
                        await runner.stop()
                finally:
                    if live is not None:
                        await live.aclose()
            finally:
                try:
                    if object_store is not None:
                        await object_store.aclose()
                finally:
                    if provenance_engine is not None:
                        await asyncio.to_thread(provenance_engine.dispose)
                    if postgres is not None:
                        await asyncio.to_thread(postgres.close)

    app = FastAPI(title="ELCODE Content Generation", version=__version__, lifespan=lifespan)
    app.state.readiness = Readiness(
        status="ok",
        version=__version__,
        pipeline_backend=settings.pipeline_backend,
        models={
            alias: ReadyModel(
                kind=endpoint.kind, model_name=endpoint.model_name, provider=endpoint.provider
            )
            for alias, endpoint in models.endpoints.items()
        }
        if models is not None
        else {},
        image_model=image.model if image is not None else None,
    )
    app.state.service_authenticator = SharedSecretAuthenticator(
        current_secret=settings.service_secret,
        previous_secret=settings.service_secret_previous,
        disabled=settings.auth_disabled,
    )
    app.add_exception_handler(ServiceAuthenticationError, service_auth_error_response)

    @app.middleware("http")
    async def authenticate_v1(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path == "/v1" or request.url.path.startswith("/v1/"):
            try:
                await require_service_auth(request)
            except ServiceAuthenticationError as exc:
                return await service_auth_error_response(request, exc)
        return await call_next(request)

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(v1_router)
    return app
