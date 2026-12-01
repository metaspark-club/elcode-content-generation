"""Offline OpenAI compatibility scenarios for #89 / #161."""

import asyncio
import json
import logging
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from content_gen.adapters.fakes.image import FakeImageWorker
from content_gen.adapters.real.openai_compat import build_model_ports
from content_gen.ports.model import (
    ChatMessage,
    ImageInput,
    ModelCall,
    ModelError,
    ModelFailureReason,
    Usage,
)
from content_gen.ports.registry import ModelRegistry, ModelRegistryError

_KEY = "test-sovereign-key"
_ERROR_BODY = "private-response-body"
_CONTENT = ' { "ok": true } '
_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}
_CALL = ModelCall(
    "C1", "plan@1.0.0", "text-main", "selected-model", 0.1, 0.8, 32, 17, False, "answer.v1"
)
_MESSAGES = (ChatMessage("user", "Return JSON"), ChatMessage("assistant", "Ready"))
_CHAT: dict[str, object] = {
    "choices": [
        {
            "message": {"content": _CONTENT, "reasoning_content": "private reasoning"},
            "finish_reason": "stop",
        }
    ]
}


def _registry(tmp_path: Path, mode: str, text_options: str) -> ModelRegistry:
    path = tmp_path / "models.toml"
    path.write_text(
        "".join(
            f'''\
[[endpoints]]
alias = "{kind}-main"
kind = "{kind}"
base_url = "https://{kind}.test/v1"
model_name = "{kind}-served"
supports_guided_json = true
supports_reasoning = true
timeout_s = 12.0
api_key_env = "SOVEREIGN_API_KEY"
json_mode = "{mode}"
reasoning_request = {{reasoning_effort = "low"}}
'''
            + (text_options if kind == "text" else "")
            for kind in ("text", "vision", "embedding")
        ),
        encoding="utf-8",
    )
    return ModelRegistry.from_toml(path)


@pytest.mark.parametrize(
    "scenario",
    [
        "json-schema-mode",
        "json-object-mode",
        "no-json-mode",
        "reasoning-off",
        "reasoning-on",
        "reasoning-off-request-sent",
        "reasoning-on-request-sent",
        "max-tokens-headroom-added",
        "truncated-null-content-errors",
        "usage-and-cost",
        "think-block-stripped",
        "retryable-statuses",
        "non-retryable",
        "no-secret-in-errors",
        "vision-data-url",
        "embeddings-order",
        "missing-key",
    ],
)
def test_openai_wire_contract(
    scenario: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#89 / #161 / #176: protect request modes, token limits and failure classification."""
    mode = {
        "json-object-mode": "json_object",
        "no-json-mode": "none",
    }.get(scenario, "json_schema")
    has_off_request = scenario in {"reasoning-off-request-sent", "reasoning-on-request-sent"}
    text_options = (
        'reasoning_off_request = {reasoning_effort = "none", reasoning = {enabled = false}}\n'
        if has_off_request
        else ""
    )
    if scenario == "max-tokens-headroom-added":
        text_options = "max_tokens_headroom = 4096\n"
    registry = _registry(tmp_path, mode, text_options)
    env = {} if scenario == "missing-key" else {"SOVEREIGN_API_KEY": _KEY}
    store = FakeImageWorker()
    store.objects.update({"image.png": b"\x89PNG\r\n\x1a\n", "unknown": b"not an image"})

    async def run() -> None:
        requests: list[httpx.Request] = []
        status: int | None = 200
        payload = _CHAT

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            assert request.headers["Authorization"] == f"Bearer {_KEY}"
            if status is None:
                raise httpx.ReadTimeout("provider timeout", request=request)
            if status != 200 or scenario == "no-secret-in-errors":
                return httpx.Response(status, text=f"{_ERROR_BODY}: {_KEY}")
            return httpx.Response(status, json=payload)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            if scenario == "missing-key":
                with pytest.raises(ModelRegistryError, match="SOVEREIGN_API_KEY"):
                    build_model_ports(registry, env=env, store=store, client=client)
                return
            ports = build_model_ports(registry, env=env, store=store, client=client)
            try:
                if scenario == "vision-data-url":
                    call = replace(_CALL, model_alias="vision-main", model_name="vision-served")
                    response = await ports.vision.chat(
                        call, _MESSAGES, [ImageInput("a1", "image.png")], _SCHEMA
                    )
                    assert response.content == _CONTENT
                    assert requests[-1].url == "https://vision.test/v1/chat/completions"
                    assert json.loads(requests[-1].content)["messages"] == [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Return JSON"},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                                },
                            ],
                        },
                        {"role": "assistant", "content": "Ready"},
                    ]
                    with pytest.raises(ModelError) as error:
                        await ports.vision.chat(
                            call, _MESSAGES, [ImageInput("a2", "unknown")], _SCHEMA
                        )
                    assert not error.value.retryable
                elif scenario == "embeddings-order":
                    assert ports.embedder is not None
                    payload = {
                        "data": [
                            {"index": 1, "embedding": [3.0, 4.0]},
                            {"index": 0, "embedding": [1.0, 2.0]},
                        ]
                    }
                    assert await ports.embedder.embed(["first", "second"]) == [
                        (1.0, 2.0),
                        (3.0, 4.0),
                    ]
                    assert requests[-1].url == "https://embedding.test/v1/embeddings"
                    assert json.loads(requests[-1].content) == {
                        "model": "embedding-served",
                        "input": ["first", "second"],
                    }
                    payload = {
                        "data": [
                            {"index": 0, "embedding": [1.0, 2.0]},
                            {"index": 1, "embedding": [3.0]},
                        ]
                    }
                    with pytest.raises(ModelError) as error:
                        await ports.embedder.embed(["first", "second"])
                    assert not error.value.retryable
                elif scenario in {"retryable-statuses", "non-retryable", "no-secret-in-errors"}:
                    statuses = {
                        "retryable-statuses": (429, 503, None),
                        "non-retryable": (400, 401),
                        "no-secret-in-errors": (401, 200),
                    }[scenario]
                    for outcome in statuses:
                        status = outcome
                        with pytest.raises(ModelError) as error:
                            await ports.text.chat(_CALL, _MESSAGES, _SCHEMA)
                        assert error.value.retryable == (scenario == "retryable-statuses")
                        assert error.value.reason is {
                            None: ModelFailureReason.TIMEOUT,
                            200: ModelFailureReason.MALFORMED_RESPONSE,
                        }.get(status, ModelFailureReason.HTTP_STATUS)
                        assert error.value.http_status == (None if status == 200 else status)
                        assert _KEY not in str(error.value)
                        assert _ERROR_BODY not in str(error.value)
                elif scenario == "truncated-null-content-errors":
                    for content in (None, ""):
                        payload = {
                            "choices": [
                                {"message": {"content": content}, "finish_reason": "length"}
                            ]
                        }
                        with pytest.raises(
                            ModelError, match=r"^Model answer truncated at max_tokens$"
                        ) as error:
                            await ports.text.chat(_CALL, _MESSAGES, _SCHEMA)
                        assert not error.value.retryable
                        assert error.value.reason is ModelFailureReason.TRUNCATED_ANSWER
                else:
                    if scenario == "usage-and-cost":
                        payload = {
                            **_CHAT,
                            "model": "actual-model",
                            "usage": {
                                "prompt_tokens": 3,
                                "completion_tokens": 4,
                                "cost": 0.001,
                            },
                        }
                    if scenario == "think-block-stripped":
                        # Inline reasoning must never reach schema validation (AGENTS rule 2).
                        payload = {
                            "choices": [
                                {
                                    "message": {"content": "<think>draft {x}</think>\n" + _CONTENT},
                                    "finish_reason": "stop",
                                }
                            ]
                        }
                    call = replace(
                        _CALL,
                        reasoning=scenario in {"reasoning-on", "reasoning-on-request-sent"},
                        seed=None if scenario == "no-json-mode" else _CALL.seed,
                    )
                    response = await ports.text.chat(call, _MESSAGES, _SCHEMA)
                    assert requests[-1].url == "https://text.test/v1/chat/completions"
                    body = json.loads(requests[-1].content)
                    assert body.pop("model") == "selected-model"
                    assert body.pop("messages") == [
                        {"role": "user", "content": "Return JSON"},
                        {"role": "assistant", "content": "Ready"},
                    ]
                    expected_format = {
                        "json_schema": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "answer_v1",
                                "schema": _SCHEMA,
                                "strict": True,
                            },
                        },
                        "json_object": {"type": "json_object"},
                        "none": None,
                    }[mode]
                    assert body.pop("response_format", None) == expected_format
                    if call.reasoning:
                        assert body.pop("reasoning_effort") == "low"
                    elif has_off_request:
                        assert body.pop("reasoning_effort") == "none"
                        assert body.pop("reasoning") == {"enabled": False}
                    if call.seed is not None:
                        assert body.pop("seed") == 17
                    assert body == {
                        "temperature": 0.1,
                        "top_p": 0.8,
                        "max_tokens": 4128 if scenario == "max-tokens-headroom-added" else 32,
                    }
                    assert response.content == (
                        _CONTENT.lstrip() if scenario == "think-block-stripped" else _CONTENT
                    )
                    assert response.finish_reason == "stop"
                    assert response.latency_ms >= 0
                    if scenario == "usage-and-cost":
                        assert response.model_name == "actual-model"
                        assert response.usage == Usage(3, 4, cost=0.001)
                        assert response.usage.prompt_tokens_reported
                        assert response.usage.completion_tokens_reported
                    else:
                        assert response.model_name == _CALL.model_name
                        assert response.usage == Usage(0, 0, cost=None)
                        assert not response.usage.prompt_tokens_reported
                        assert not response.usage.completion_tokens_reported
            finally:
                await ports.aclose()

    with caplog.at_level(logging.DEBUG):
        asyncio.run(run())
    assert _KEY not in caplog.text
    assert _ERROR_BODY not in caplog.text
