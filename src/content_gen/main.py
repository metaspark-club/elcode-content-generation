"""FastAPI application factory. Run with ``uvicorn --factory content_gen.main:create_app``.

The app is built on demand (no import-time instance) so a missing service secret fails
at startup, not on import."""

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, Request, Response
from sqlalchemy import Engine, create_engine
from starlette.middleware.base import RequestResponseEndpoint

from content_gen import __version__
from content_gen.api.auth import (
    ServiceAuthenticationError,
    SharedSecretAuthenticator,
    require_service_auth,
    service_auth_error_response,
)
from content_gen.api.errors import register_exception_handlers
from content_gen.api.health import router as health_router
from content_gen.api.operations import v1_router
from content_gen.config import Settings, get_settings
from content_gen.contracts.shared import CONTENT_OPERATIONS
from content_gen.logging import configure_logging
from content_gen.operations.executor import Executor, ExecutorFactory
from content_gen.operations.models import OperationRecord, TerminalOutcome
from content_gen.operations.provenance import InMemoryProvenanceSink, ProvenanceSink
from content_gen.operations.runner import OperationRunner, Pipeline, RunnerConfig, StageContext
from content_gen.operations.store import InMemoryOperationStore, OperationStore
from content_gen.operations.stubs import run_stub
from content_gen.persistence import PostgresOperationStore, upgrade_database
from content_gen.persistence.provenance import PostgresProvenanceSink


async def _stub_pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
    await ctx.stage("stub", 1, 1)
    return await asyncio.to_thread(run_stub, record)


def create_app(
    settings: Settings | None = None,
    *,
    store: OperationStore | None = None,
    executor_factory: ExecutorFactory | None = None,
    pipelines: Mapping[str, Pipeline] | None = None,
    provenance_sink: ProvenanceSink | None = None,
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

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        postgres: PostgresOperationStore | None = None
        operation_store = store
        if operation_store is None:
            if settings.store_backend == "postgres":
                await asyncio.to_thread(upgrade_database, settings.database_url)
                postgres = PostgresOperationStore.from_url(settings.database_url)
                operation_store = postgres
            else:
                operation_store = InMemoryOperationStore()
        app.state.operation_store = operation_store
        runner: OperationRunner | None = None
        provenance_engine: Engine | None = None
        try:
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
                if pipelines is not None:
                    runner_pipelines.update(pipelines)
                operation_runner = OperationRunner(
                    operation_store,
                    runner_pipelines,
                    RunnerConfig(workers=settings.runner_workers),
                    provenance_sink=sink,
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
                if runner is not None:
                    await runner.stop()
            finally:
                if provenance_engine is not None:
                    await asyncio.to_thread(provenance_engine.dispose)
                if postgres is not None:
                    await asyncio.to_thread(postgres.close)

    app = FastAPI(title="ELCODE Content Generation", version=__version__, lifespan=lifespan)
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
