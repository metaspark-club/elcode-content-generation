"""MI-081: the standalone cut-out operation requires a pinned photo and a backend."""

from typing import cast

import pytest
from fastapi.testclient import TestClient

from content_gen.adapters.fakes import FakeLLM, FakeVisionLLM
from content_gen.config import Settings
from content_gen.main import create_app
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping
from content_gen.prompts.registry import PromptRegistry

from .caption_scripts import registries as shared_registries
from .visual_scripts import VisualHarness, VisualWorker, assert_error, fixture_request

registries = shared_registries


@pytest.mark.parametrize(
    ("field", "value", "path"),
    [
        ("source_revision_id", "00000000-0000-4000-8000-000000000001", "$.depends_on"),
        ("s3_key", "photos/../source.png", "$.input.s3_key"),
    ],
)
def test_reject_unpinned_or_unsafe_source(field: str, value: str, path: str) -> None:
    """MI-081: refuse a photo with the wrong revision pin or a key that escapes its directory."""
    request = fixture_request("remove_background")
    cast(dict[str, object], request["input"])[field] = value
    settings = Settings(auth_disabled=True, environment="local", store_backend="memory")
    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/operations", json=request)
    assert response.status_code == 422
    assert response.json()["details"]["violations"][0]["path"] == path


def test_remove_background_without_worker(
    registries: tuple[PromptRegistry, ModelRegistry],
) -> None:
    """MI-081: live service without cut-out capability returns a permanent error."""
    result = VisualHarness(
        FakeLLM({}), FakeVisionLLM({}), VisualWorker(), cutout_enabled=False
    ).submit(fixture_request("remove_background"), registries)
    assert_error(result, "unavailable")
    error = mapping(result["error"])
    assert error["retryable"] is False
    assert error["message"] == "Cut-out backend is not configured"
