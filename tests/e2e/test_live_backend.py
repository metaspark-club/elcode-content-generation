"""Service backend selection and readiness for #93 and #161."""

from pathlib import Path
from typing import cast

import pytest
from fastapi import BackgroundTasks
from fastapi.testclient import TestClient
from pydantic import SecretStr

from content_gen import __version__
from content_gen.config import Settings
from content_gen.contracts.shared import CONTENT_OPERATIONS
from content_gen.main import _stub_pipeline, create_app
from content_gen.operations.executor import ExecutorFactory
from content_gen.operations.models import OperationRecord, TerminalOutcome
from content_gen.operations.runner import OperationRunner, StageContext
from content_gen.ports.registry import ModelRegistryError
from content_gen.wiring import LivePipelines

MODEL_KINDS = ("text", "vision", "embedding")
PROVIDER_KEY = "offline-provider-key"
SERVICE_SECRET = "fake-live-backend-test-secret-not-for-production"
IMAGE_CONFIG = Path(__file__).resolve().parents[2] / "config" / "image.sovereign.toml"


async def custom_pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
    return TerminalOutcome("cancelled")


@pytest.mark.parametrize(
    "scenario",
    [
        "stub-default",
        "live-wires-all-operations",
        "live-missing-config",
        "live-missing-key",
        "live-closes-on-shutdown",
        "explicit-pipelines-win",
    ],
)
def test_service_backend(scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#93 / #161: wire the selected backend and report only safe model metadata."""
    for variable in (
        "CONTENT_GEN_PIPELINE_BACKEND",
        "CONTENT_GEN_MODELS_CONFIG",
        "CONTENT_GEN_IMAGE_CONFIG",
        "SOVEREIGN_API_KEY",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("CONTENT_GEN_OBJECTS_DIR", str(tmp_path / "objects"))
    backend = "stub" if scenario == "stub-default" else "live"
    if backend == "live":
        monkeypatch.setenv("CONTENT_GEN_PIPELINE_BACKEND", backend)
    if scenario in {"live-wires-all-operations", "live-missing-key", "live-closes-on-shutdown"}:
        config = tmp_path / "models.toml"
        config.write_text(
            "\n".join(
                f"""[[endpoints]]
alias = "{kind}-main"
kind = "{kind}"
base_url = "https://url-user:url-password@provider.test/v1"
api_key_env = "SOVEREIGN_API_KEY"
model_name = "test-{kind}"
supports_guided_json = false
supports_reasoning = false
timeout_s = 10.0
"""
                for kind in MODEL_KINDS
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("CONTENT_GEN_MODELS_CONFIG", str(config))
        if scenario != "live-missing-key":
            monkeypatch.setenv("SOVEREIGN_API_KEY", PROVIDER_KEY)
    if scenario == "live-wires-all-operations":
        image = tmp_path / "image.toml"
        image.write_text(
            IMAGE_CONFIG.read_text(encoding="utf-8").replace(
                "backend.sovereigneg.com", "image.test"
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("CONTENT_GEN_IMAGE_CONFIG", str(image))

    settings = Settings(
        service_secret=SecretStr(SERVICE_SECRET),
        auth_disabled=False,
        store_backend="memory",
        _env_file=None,
    )
    if scenario == "live-missing-config":
        with (
            pytest.raises(RuntimeError, match="CONTENT_GEN_MODELS_CONFIG"),
            TestClient(create_app(settings)),
        ):
            pytest.fail("Startup accepted a missing model configuration")
        return
    if scenario == "live-missing-key":
        with (
            pytest.raises(ModelRegistryError, match="SOVEREIGN_API_KEY") as error,
            TestClient(create_app(settings)),
        ):
            pytest.fail("Startup accepted a missing provider key")
        assert PROVIDER_KEY not in str(error.value)
        return

    closed: list[LivePipelines] = []
    if scenario == "live-closes-on-shutdown":
        original_close = LivePipelines.aclose

        async def record_close(wiring: LivePipelines) -> None:
            await original_close(wiring)
            closed.append(wiring)

        monkeypatch.setattr(LivePipelines, "aclose", record_close)

    overrides = (
        {"content.clarify": custom_pipeline} if scenario == "explicit-pipelines-win" else None
    )
    app = create_app(settings, pipelines=overrides)
    with TestClient(app) as client:
        factory = cast(ExecutorFactory, app.state.executor_factory)
        runner = factory(app.state.operation_store, BackgroundTasks())
        assert isinstance(runner, OperationRunner)
        assert runner._pipelines.keys() == CONTENT_OPERATIONS
        if scenario == "live-closes-on-shutdown":
            assert not closed
        elif overrides is not None:
            assert runner._pipelines["content.clarify"] is custom_pipeline
        else:
            live = scenario == "live-wires-all-operations"
            for pipeline in runner._pipelines.values():
                assert (pipeline is _stub_pipeline) == (not live)
            response = client.get("/readyz")
            assert response.status_code == 200
            assert response.json() == {
                "status": "ok",
                "version": __version__,
                "pipeline_backend": backend,
                "models": {
                    f"{kind}-main": {
                        "kind": kind,
                        "model_name": f"test-{kind}",
                        "provider": "openai-compatible",
                    }
                    for kind in MODEL_KINDS
                }
                if live
                else {},
                "image_model": "flux-2-dev" if live else None,
            }
            for private in (PROVIDER_KEY, SERVICE_SECRET, "url-password", "SOVEREIGN_API_KEY"):
                assert private not in response.text

    if scenario == "live-closes-on-shutdown":
        assert len(closed) == 1
