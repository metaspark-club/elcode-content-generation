"""Live wiring and credential guard for #162 / #161, using no network."""

import asyncio
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from threading import Event

import httpx
import pytest

from content_gen.adapters.fakes import HashEmbedder
from content_gen.adapters.fakes.image import FakeImageWorker
from content_gen.adapters.real.local_object_store import EncodedLocalObjectStore, LocalObjectStore
from content_gen.contracts.shared import CONTENT_OPERATIONS
from content_gen.evals import cli
from content_gen.evals.cli import main
from content_gen.evals.runner import LiveConfig, run_set
from content_gen.evals.sets import JSON_OBJECT, ROOT, EvalCase, EvalSet, Expectation, load_set
from content_gen.ports.image import GenerateImageRequest, UpscaleImageRequest
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping, strings
from content_gen.wiring import (
    ImageModelConfig,
    ImageWorkerConfig,
    build_live_pipelines,
)

from .caption_scripts import ENGLISH, caption_script, load_snapshot, pin_snapshot
from .visual_scripts import TEMPLATE, direction_reply, passing_scores

MODELS = ROOT / "config" / "models.sovereign.toml"


def local_models(workdir: Path) -> Path:
    path = workdir / "models.toml"
    path.write_text(
        MODELS.read_text("utf-8")
        .replace('api_key_env = "SOVEREIGN_API_KEY"\n', "")
        .replace("https://backend.sovereigneg.com/v1", "http://models.test/v1")
        .replace('provider = "sovereigneg"', 'provider = "self-hosted"'),
        "utf-8",
    )
    return path


@pytest.mark.parametrize(
    "scenario",
    [
        "construction",
        "captions",
        "missing-key",
        "fake-image",
        "timeout",
        "invalid-config",
        "parity-text",
        "parity-missing-worker",
        "parity-failed-case",
        "parity-worker",
    ],
)
def test_live_wiring(
    scenario: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """#87 / #162: configured credentials, worker routing and parity fail-closed behavior."""
    if scenario == "missing-key":
        monkeypatch.delenv("SOVEREIGN_API_KEY", raising=False)
        assert (
            main(
                [
                    "run",
                    "smoke",
                    "--backend",
                    "live",
                    "--models",
                    str(MODELS),
                    "--runs-dir",
                    str(tmp_path),
                ]
            )
            == 2
        )
        assert "SOVEREIGN_API_KEY" in capsys.readouterr().err
        assert not list(tmp_path.iterdir())
        return

    if scenario == "invalid-config":
        monkeypatch.setenv("SOVEREIGN_API_KEY", "offline-test-key")
        matrix = tmp_path / "image.toml"
        matrix.write_text(
            'baseline = "unused"\nsets = ["smoke"]\n'
            '[image]\nbase_url = "https://user:dummy-key@provider.test/v1"\n'
            '[[roles]]\nname = "image"\nkind = "image"\ncandidates = ["model"]\n',
            "utf-8",
        )
        for args in (
            ["run", "smoke", "--backend", "live", "--image-matrix", str(matrix)],
            ["compare", "--matrix", str(matrix)],
        ):
            assert main(args) == 2
            error = capsys.readouterr().err
            assert "base_url" in error
            assert "dummy-key" not in error
        return

    if scenario == "parity-missing-worker":
        models = local_models(tmp_path)
        assert (
            main(
                [
                    "run",
                    "smoke",
                    "--case",
                    "regenerate_background_happy_path",
                    "--backend",
                    "live",
                    "--parity",
                    "--models",
                    str(models),
                    "--runs-dir",
                    str(tmp_path / "runs"),
                ]
            )
            == 2
        )
        assert "Visual parity requires --image-worker and --objects-dir" in capsys.readouterr().err
        assert not (tmp_path / "runs").exists()
        return

    if scenario == "parity-failed-case":

        def rejected(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/v1/chat/completions"
            return httpx.Response(400, request=request)

        monkeypatch.setattr(
            cli, "LiveConfig", partial(LiveConfig, transport=httpx.MockTransport(rejected))
        )
        assert (
            main(
                [
                    "run",
                    "smoke",
                    "--case",
                    "clarify_happy_path",
                    "--backend",
                    "live",
                    "--parity",
                    "--models",
                    str(local_models(tmp_path)),
                    "--runs-dir",
                    str(tmp_path / "runs"),
                ]
            )
            == 1
        )
        assert "0/1 cases passed" in capsys.readouterr().out
        return

    if scenario in {"captions", "timeout", "parity-text"}:
        captions(tmp_path, timed_out=scenario == "timeout", parity=scenario == "parity-text")
        return

    if scenario in {"fake-image", "parity-worker"}:
        visual(tmp_path, parity=scenario == "parity-worker")
        return

    def reject(request: httpx.Request) -> httpx.Response:
        pytest.fail(f"Wiring made an unexpected HTTP request to {request.url}")

    asyncio.run(construct(tmp_path, httpx.MockTransport(reject)))


async def construct(workdir: Path, transport: httpx.MockTransport) -> None:
    async with httpx.AsyncClient(transport=transport) as client:
        for image in (
            None,
            ImageModelConfig(
                base_url="https://provider.test/v1",
                api_key_env="SOVEREIGN_API_KEY",
                model="image",
                size="896x1120",
                supports_seed=False,
                supports_references=False,
                timeout_s=60,
            ),
        ):
            wiring = build_live_pipelines(
                ModelRegistry.from_toml(MODELS),
                env={"SOVEREIGN_API_KEY": "offline-test-key"},
                workdir=workdir,
                image=image,
                client=client,
            )
            try:
                assert wiring.pipelines.keys() == CONTENT_OPERATIONS
                assert all(callable(pipeline) for pipeline in wiring.pipelines.values())
            finally:
                await wiring.aclose()


def captions(workdir: Path, *, timed_out: bool, parity: bool) -> None:
    smoke = load_set("smoke")
    case = next(case for case in smoke.cases if case.operation_type == "content.generate_captions")
    snapshot = load_snapshot("elcode_full")
    payload: dict[str, object] = dict(case.payload())
    payload["input"] = {"language": "en", "user_request": ENGLISH}
    pin_snapshot(payload, snapshot)
    case = EvalCase.model_validate(
        {**case.model_dump(exclude={"request_fixture"}), "request": payload}
    )
    responses = [
        (set(JSON_OBJECT.validate_json(replies[0].content)), replies[0].content)
        for replies in caption_script(snapshot).values()
    ]
    provider_started = Event()

    async def send(request: httpx.Request) -> httpx.Response:
        if timed_out:
            provider_started.set()
            await asyncio.sleep(1)
        assert request.headers.get("Authorization") == (
            None if parity else "Bearer offline-test-key"
        )
        body = JSON_OBJECT.validate_json(request.content)
        if request.url.path.endswith("/embeddings"):
            vectors = await HashEmbedder().embed(strings(body["input"]))
            return httpx.Response(
                200,
                json={
                    "data": [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)]
                },
            )
        guided = mapping(mapping(body["response_format"])["json_schema"])
        schema = mapping(guided["schema"])
        required = set(strings(schema["required"]))
        properties = set(mapping(schema["properties"]))
        (content,) = [answer for keys, answer in responses if required <= keys <= properties]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 7, "cost": 0.01},
            },
        )

    live = LiveConfig(
        ModelRegistry.from_toml(local_models(workdir) if parity else MODELS),
        {} if parity else {"SOVEREIGN_API_KEY": "offline-test-key"},
        workdir,
        transport=httpx.MockTransport(send),
        parity=parity,
    )
    (result,) = run_set(
        EvalSet(smoke.name, [case]), backend="live", live=live, timeout_s=0.6 if timed_out else 30
    )
    if timed_out:
        assert provider_started.is_set()
        assert result.status == "failed"
        (record,) = result.call_records
        assert record.params["cost"] == 0.01
        return
    assert result.status == "succeeded"
    assert result.passed
    assert {row.agent for row in result.call_records} == {"C0", "C1", "C2", "C3", "C5", "C6"}
    assert all(row.params["cost"] == 0.01 for row in result.call_records)


def visual(workdir: Path, *, parity: bool) -> None:
    case = EvalCase(
        id="live-fake-background",
        operation_type="content.regenerate_background",
        request_fixture="regenerate_background/happy_path",
        expect=Expectation(state="succeeded"),
    )
    snapshot = mapping(mapping(case.payload()["input"])["snapshot"])
    replies = iter([direction_reply(TEMPLATE, snapshot), *passing_scores()])

    objects = workdir / "shared-objects"
    objects.mkdir()
    worker = FakeImageWorker()
    store = EncodedLocalObjectStore(LocalObjectStore(objects))

    async def send(request: httpx.Request) -> httpx.Response:
        if request.url.host == "worker.test":
            assert request.headers.get("Authorization") == "Bearer offline-worker-key"
            path = request.url.path
            if path == "/v1/images/generate":
                payload = json.loads(request.content)
                job = await worker.generate(GenerateImageRequest(**payload))
                return httpx.Response(202, json={"job_id": job})
            if path == "/v1/images/upscale":
                payload = json.loads(request.content)
                job = await worker.upscale(UpscaleImageRequest(**payload))
                return httpx.Response(202, json={"job_id": job})
            assert request.method == "GET"
            assert path.startswith("/v1/images/jobs/")
            outcome = await worker.job(path.rsplit("/", 1)[-1])
            for output in outcome.outputs:
                await store.put(output.s3_key, worker.read(output.s3_key), "image/png")
            return httpx.Response(200, json=asdict(outcome))
        assert request.url.path.endswith("/chat/completions")
        reply = next(replies)
        return httpx.Response(200, json={"choices": [{"message": {"content": reply.content}}]})

    live = LiveConfig(
        ModelRegistry.from_toml(local_models(workdir) if parity else MODELS),
        {"WORKER_KEY": "offline-worker-key"}
        if parity
        else {"SOVEREIGN_API_KEY": "offline-test-key"},
        workdir,
        transport=httpx.MockTransport(send),
        image_worker=ImageWorkerConfig(
            base_url="http://worker.test",
            api_key_env="WORKER_KEY",
            timeout_s=10,
        )
        if parity
        else None,
        objects_dir=objects if parity else None,
        parity=parity,
    )
    (result,) = run_set(EvalSet("visual", [case]), backend="live", live=live)
    assert result.passed
    assert [record.agent for record in result.call_records] == ["V1", "V3", "V3"]
    if parity:
        # Every passing background is delivered as a candidate, so both are upscaled.
        assert [type(req) for req in worker.requests] == [
            GenerateImageRequest,
            UpscaleImageRequest,
            UpscaleImageRequest,
        ]
