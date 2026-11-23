"""Liveness and readiness endpoints."""

from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel

from content_gen import __version__
from content_gen.ports.registry import EndpointKind

router = APIRouter()


class Health(BaseModel):
    status: str
    version: str


@router.get("/healthz")
def healthz() -> Health:
    return Health(status="ok", version=__version__)


class ReadyModel(BaseModel):
    kind: EndpointKind
    model_name: str
    provider: str


class Readiness(Health):
    pipeline_backend: Literal["stub", "live"]
    models: dict[str, ReadyModel]
    image_model: str | None


@router.get("/readyz")
def readyz(request: Request) -> Readiness:
    readiness: Readiness = request.app.state.readiness
    return readiness
