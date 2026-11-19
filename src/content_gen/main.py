"""FastAPI application factory. Run with ``uvicorn --factory content_gen.main:create_app``.

The app is built on demand (no import-time instance) so a missing service secret fails
at startup, not on import."""

import logging

from fastapi import BackgroundTasks, FastAPI

from content_gen import __version__
from content_gen.api.auth import (
    ServiceAuthenticationError,
    SharedSecretAuthenticator,
    service_auth_error_response,
)
from content_gen.api.errors import register_exception_handlers
from content_gen.api.health import router as health_router
from content_gen.api.operations import v1_router
from content_gen.config import Settings, get_settings
from content_gen.operations.executor import Executor, ExecutorFactory, StubExecutor
from content_gen.operations.store import InMemoryOperationStore, OperationStore


def create_store() -> OperationStore:
    return InMemoryOperationStore()


def create_executor(store: OperationStore, tasks: BackgroundTasks) -> Executor:
    return StubExecutor(store, tasks)


def create_app(
    settings: Settings | None = None,
    *,
    store: OperationStore | None = None,
    executor_factory: ExecutorFactory | None = None,
) -> FastAPI:
    settings = settings if settings is not None else get_settings()
    if settings.auth_disabled and settings.environment != "local":
        raise RuntimeError("auth_disabled is permitted only in environment=local")
    if settings.service_secret is None and not settings.auth_disabled:
        raise RuntimeError("service_secret must be configured to enable service authentication")
    for name, secret in (
        ("service_secret", settings.service_secret),
        ("service_secret_previous", settings.service_secret_previous),
    ):
        if secret is not None and len(secret.get_secret_value()) < 32:
            raise RuntimeError(f"{name} must contain at least 32 characters")
    if settings.auth_disabled:
        logging.getLogger(__name__).warning("auth disabled")

    app = FastAPI(title="ELCODE Content Generation", version=__version__)
    app.state.service_authenticator = SharedSecretAuthenticator(
        current_secret=settings.service_secret,
        previous_secret=settings.service_secret_previous,
        disabled=settings.auth_disabled,
    )
    app.add_exception_handler(ServiceAuthenticationError, service_auth_error_response)
    app.state.operation_store = store if store is not None else create_store()
    app.state.executor_factory = (
        executor_factory if executor_factory is not None else create_executor
    )
    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(v1_router)
    return app
