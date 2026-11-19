"""FastAPI application factory. Run with ``uvicorn content_gen.main:app``."""

from fastapi import FastAPI

from content_gen import __version__
from content_gen.api.health import router as health_router


def create_app() -> FastAPI:
    app = FastAPI(title="ELCODE Content Generation", version=__version__)
    app.include_router(health_router)
    return app


app = create_app()
