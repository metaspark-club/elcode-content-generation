"""FastAPI application factory. Run with ``uvicorn content_gen.main:app``."""

from fastapi import BackgroundTasks, FastAPI

from content_gen import __version__
from content_gen.api.errors import register_exception_handlers
from content_gen.api.health import router as health_router
from content_gen.api.operations import v1_router
from content_gen.operations.executor import Executor, ExecutorFactory, StubExecutor
from content_gen.operations.store import InMemoryOperationStore, OperationStore


def create_store() -> OperationStore:
    return InMemoryOperationStore()


def create_executor(store: OperationStore, tasks: BackgroundTasks) -> Executor:
    return StubExecutor(store, tasks)


def create_app(
    *, store: OperationStore | None = None, executor_factory: ExecutorFactory | None = None
) -> FastAPI:
    app = FastAPI(title="ELCODE Content Generation", version=__version__)
    app.state.operation_store = store if store is not None else create_store()
    app.state.executor_factory = (
        executor_factory if executor_factory is not None else create_executor
    )
    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(v1_router)
    return app


app = create_app()
