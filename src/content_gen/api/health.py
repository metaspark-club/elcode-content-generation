"""Liveness endpoint."""

from fastapi import APIRouter
from pydantic import BaseModel

from content_gen import __version__

router = APIRouter()


class Health(BaseModel):
    status: str
    version: str


@router.get("/healthz")
def healthz() -> Health:
    return Health(status="ok", version=__version__)
