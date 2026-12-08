"""Service backend selection and readiness for #93 and #161."""

from pathlib import Path
from typing import cast

import pytest
from fastapi import BackgroundTasks
from fastapi.testclient import TestClient
from pydantic import SecretStr

from content_gen import __version__
from content_gen.adapters.real.image_worker import HttpImageWorker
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
        "live-worker",
        "live-worker-and-hosted",
        "live-worker-and-hosted-missing-key",
        "live-worker-missing-store",
        "live-worker-missing-key",
        "live-worker-invalid-config",
        "explicit-pipelines-win",
    ],
)
def test_service_backend(scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#93 / #161: wire the selected backend and report only safe model metadata."""
    for variable in (
        "CONTENT_GEN_PIPELINE_BACKEND",
        "CONTENT_GEN_MODELS_CONFIG",
        "CONTENT_GEN_IMAGE_CONFIG",
        "CONTENT_GEN_IMAGE_WORKER_CONFIG",
        "SOVEREIGN_API_KEY",
        "IMAGE_WORKER_API_KEY",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("CONTENT_GEN_OBJECTS_DIR", str(tmp_path / "objects"))
    backend = "stub" if scenario == "stub-default" else "live"
    if backend == "live":
        monkeypatch.setenv("CONTENT_GEN_PIPELINE_BACKEND", backend)
    worker_mode = scenario == "live-worker" or scenario.startswith("live-worker-")
    if worker_mode or scenario in {
        "live-wires-all-operations",
        "live-missing-key",
        "live-closes-on-shutdown",
    }:
        config = tmp_path / "models.toml"
        auth = "" if worker_mode else 'api_key_env = "SOVEREIGN_API_KEY"\n'
        config.write_text(
            "\n".join(
                f"""[[endpoints]]
alias = "{kind}-main"
kind = "{kind}"
base_url = "https://url-user:url-password@provider.test/v1"
{auth}model_name = "test-{kind}"
supports_guided_json = false
supports_reasoning = false
timeout_s = 10.0
"""
                for kind in MODEL_KINDS
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("CONTENT_GEN_MODELS_CONFIG", str(config))
        if not worker_mode and scenario != "live-missing-key":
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
    if worker_mode:
        image_worker = tmp_path / "worker.toml"
        worker_host = (
            "http://user:invalid-embedded-credential@worker.test"
            if scenario == "live-worker-invalid-config"
            else "http://worker.test"
        )
        image_worker.write_text(
            f'base_url = "{worker_host}"\ntimeout_s = 10.0\napi_key_env = "IMAGE_WORKER_API_KEY"\n',
            "utf-8",
        )
        monkeypatch.setenv("CONTENT_GEN_IMAGE_WORKER_CONFIG", str(image_worker))
        if scenario != "live-worker-missing-store":
            shared = tmp_path / "shared-worker-output"
            shared.mkdir()
            monkeypatch.setenv("CONTENT_GEN_OBJECTS_DIR", str(shared))
        if scenario != "live-worker-missing-key":
            monkeypatch.setenv("IMAGE_WORKER_API_KEY", "offline-worker-key")
        if scenario.startswith("live-worker-and-hosted"):
            monkeypatch.setenv("CONTENT_GEN_IMAGE_CONFIG", str(IMAGE_CONFIG))
            if scenario == "live-worker-and-hosted":
                monkeypatch.setenv("SOVEREIGN_API_KEY", PROVIDER_KEY)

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
    worker_errors = {
        "live-worker-and-hosted-missing-key": (ModelRegistryError, "SOVEREIGN_API_KEY"),
        "live-worker-missing-store": (RuntimeError, "CONTENT_GEN_OBJECTS_DIR"),
        "live-worker-missing-key": (ModelRegistryError, "IMAGE_WORKER_API_KEY"),
        "live-worker-invalid-config": (RuntimeError, "CONTENT_GEN_IMAGE_WORKER_CONFIG"),
    }
    if scenario in worker_errors:
        error_type, message = worker_errors[scenario]
        with (
            pytest.raises(error_type, match=message) as worker_error,
            TestClient(create_app(settings)),
        ):
            pytest.fail("Startup accepted invalid worker configuration")
        assert "invalid-embedded-credential" not in str(worker_error.value)
        return

    closed: list[LivePipelines] = []
    if scenario == "live-closes-on-shutdown":
        original_close = LivePipelines.aclose

        async def record_close(wiring: LivePipelines) -> None:
            await original_close(wiring)
            closed.append(wiring)

        monkeypatch.setattr(LivePipelines, "aclose", record_close)
    worker_closed: list[HttpImageWorker] = []
    if scenario in {"live-worker", "live-worker-and-hosted"}:
        close_worker = HttpImageWorker.aclose

        async def record_worker_close(worker: HttpImageWorker) -> None:
            await close_worker(worker)
            worker_closed.append(worker)

        monkeypatch.setattr(HttpImageWorker, "aclose", record_worker_close)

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
            live = scenario in {
                "live-wires-all-operations",
                "live-worker",
                "live-worker-and-hosted",
            }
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
                "image_model": "flux-2-dev"
                if scenario in {"live-wires-all-operations", "live-worker-and-hosted"}
                else None,
            }
            for private in (
                PROVIDER_KEY,
                SERVICE_SECRET,
                "url-password",
                "SOVEREIGN_API_KEY",
                "offline-worker-key",
                "worker.test",
            ):
                assert private not in response.text

    if scenario == "live-closes-on-shutdown":
        assert len(closed) == 1
    if scenario in {"live-worker", "live-worker-and-hosted"}:
        assert len(worker_closed) == 1
