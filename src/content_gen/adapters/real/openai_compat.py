"""OpenAI-compatible chat, vision, and embedding adapters (#89 / #161)."""

import re
from base64 import b64encode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from content_gen.ports.embedding import EmbeddingPort
from content_gen.ports.model import (
    ChatMessage,
    ImageInput,
    ModelCall,
    ModelError,
    ModelFailureReason,
    ModelPort,
    ModelResponse,
    Usage,
    VisionModelPort,
)
from content_gen.ports.object_store import ObjectStorePort
from content_gen.ports.registry import Endpoint, ModelRegistry, ModelRegistryError

# Some open models (e.g. Qwen-class) inline their reasoning before the answer.
_THINK_BLOCK = re.compile(r"\A\s*<think>.*?</think>\s*", re.DOTALL)


class _ResponseBody(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)


class _UsageBody(_ResponseBody):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float | None = None


class _AnswerMessage(_ResponseBody):
    content: str | None = None


class _ChatChoice(_ResponseBody):
    message: _AnswerMessage
    finish_reason: str | None = None


class _ChatBody(_ResponseBody):
    choices: list[_ChatChoice] = Field(min_length=1)
    model: str | None = None
    usage: _UsageBody | None = None


class _EmbeddingRow(_ResponseBody):
    index: int
    embedding: list[float] = Field(min_length=1)


class _EmbeddingBody(_ResponseBody):
    data: list[_EmbeddingRow]


class _ListedModel(_ResponseBody):
    id: str
    supported_parameters: list[str] = Field(default_factory=list)


class _ModelsBody(_ResponseBody):
    data: list[_ListedModel]


class _OpenAIHTTP:
    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self.client = client if client is not None else httpx.AsyncClient()
        self._owns_client = client is None

    async def request[Body: _ResponseBody](
        self,
        method: str,
        path: str,
        *,
        base_url: str,
        api_key: str | None,
        schema: type[Body],
        timeout_s: float = 10.0,
        body: dict[str, object] | None = None,
    ) -> Body:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key is not None else {}
        try:
            response = await self.client.request(
                method,
                f"{base_url.rstrip('/')}{path}",
                headers=headers,
                json=body,
                timeout=timeout_s,
                follow_redirects=False,
            )
        except (httpx.TimeoutException, TimeoutError):
            raise ModelError("timeout", retryable=True, reason=ModelFailureReason.TIMEOUT) from None
        except httpx.RequestError:
            raise ModelError(
                "Model transport unavailable", retryable=True, reason=ModelFailureReason.TRANSPORT
            ) from None
        except (httpx.InvalidURL, TypeError, ValueError):
            raise ModelError(
                "Invalid model request", reason=ModelFailureReason.INVALID_REQUEST
            ) from None

        status = response.status_code
        if not response.is_success:
            retryable = status in {408, 409, 425, 429} or 500 <= status < 600
            raise ModelError(
                f"Model request failed with HTTP {status}",
                retryable=retryable,
                reason=ModelFailureReason.HTTP_STATUS,
                http_status=status,
            )
        try:
            return schema.model_validate_json(response.content)
        except ValidationError:
            raise ModelError(
                "Malformed model response", reason=ModelFailureReason.MALFORMED_RESPONSE
            ) from None

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()


def endpoint_api_key(endpoint: Endpoint, env: Mapping[str, str]) -> str | None:
    """Resolve a configured credential without putting its value in diagnostics."""
    name = endpoint.api_key_env
    if name is None:
        return None
    key = env.get(name)
    if key is None or not key.strip():
        raise ModelRegistryError(f"{endpoint.alias}: set {name} to configure model authentication")
    return key


class _ChatAdapter(_OpenAIHTTP):
    def __init__(
        self,
        registry: ModelRegistry,
        *,
        env: Mapping[str, str],
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(client)
        self._registry = registry
        self._env = env

    def _endpoint(self, call: ModelCall, kind: Literal["text", "vision"]) -> Endpoint:
        endpoint = self._registry.endpoint(call.model_alias)
        if endpoint.kind != kind:
            raise ModelRegistryError(f"{endpoint.alias!r} is not a {kind} endpoint")
        return endpoint

    async def _complete(
        self,
        endpoint: Endpoint,
        call: ModelCall,
        messages: list[dict[str, object]],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        body: dict[str, object] = {
            "model": call.model_name,
            "messages": messages,
            "temperature": call.temperature,
            "top_p": call.top_p,
            "max_tokens": call.max_tokens + endpoint.max_tokens_headroom,
        }
        if call.seed is not None:
            body["seed"] = call.seed
        if json_schema is not None:
            if endpoint.json_mode == "json_schema":
                name = re.sub(r"[^a-zA-Z0-9_-]", "_", call.output_schema or "output")[:64]
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": name, "schema": dict(json_schema), "strict": True},
                }
            elif endpoint.json_mode == "json_object":
                body["response_format"] = {"type": "json_object"}
        if call.reasoning:
            reasoning = endpoint.reasoning_request
            body.update({"reasoning": {"enabled": True}} if reasoning is None else reasoning)
        elif endpoint.reasoning_off_request is not None:
            body.update(endpoint.reasoning_off_request)

        key = endpoint_api_key(endpoint, self._env)
        start = monotonic()
        response = await self.request(
            "POST",
            "/chat/completions",
            base_url=endpoint.base_url,
            api_key=key,
            schema=_ChatBody,
            timeout_s=endpoint.timeout_s,
            body=body,
        )
        usage = response.usage
        choice = response.choices[0]
        content = choice.message.content
        if not content and choice.finish_reason == "length":
            raise ModelError(
                "Model answer truncated at max_tokens", reason=ModelFailureReason.TRUNCATED_ANSWER
            )
        if content is None:
            raise ModelError(
                "Missing model answer content", reason=ModelFailureReason.MISSING_ANSWER
            )
        return ModelResponse(
            content=_THINK_BLOCK.sub("", content, count=1),
            model_name=response.model or call.model_name,
            latency_ms=int((monotonic() - start) * 1000),
            finish_reason=choice.finish_reason or "unknown",
            usage=Usage(
                usage.prompt_tokens if usage is not None else 0,
                usage.completion_tokens if usage is not None else 0,
                usage.cost if usage is not None else None,
                prompt_tokens_reported=usage is not None
                and "prompt_tokens" in usage.model_fields_set,
                completion_tokens_reported=usage is not None
                and "completion_tokens" in usage.model_fields_set,
            ),
        )


def _messages(messages: Sequence[ChatMessage]) -> list[dict[str, object]]:
    return [{"role": message.role, "content": message.content} for message in messages]


class OpenAIChatModel(_ChatAdapter):
    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        return await self._complete(
            self._endpoint(call, "text"), call, _messages(messages), json_schema
        )


def _image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    raise ModelError("Unsupported vision image format")


class OpenAIVisionModel(_ChatAdapter):
    def __init__(
        self,
        registry: ModelRegistry,
        *,
        env: Mapping[str, str],
        store: ObjectStorePort,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(registry, env=env, client=client)
        self._store = store

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        images: Sequence[ImageInput],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        endpoint = self._endpoint(call, "vision")
        body_messages = _messages(messages)
        if images:
            last_user = next(
                (i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "user"),
                None,
            )
            if last_user is None:
                raise ModelError("Vision images require a user message")
            parts: list[dict[str, object]] = [{"type": "text", "text": messages[last_user].content}]
            for image in images:
                try:
                    data = await self._store.get(image.s3_key)
                except Exception:
                    raise ModelError("Could not read vision image") from None
                mime = _image_mime(data)
                url = f"data:{mime};base64,{b64encode(data).decode('ascii')}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            body_messages[last_user]["content"] = parts
        return await self._complete(endpoint, call, body_messages, json_schema)


class OpenAIEmbedder(_OpenAIHTTP):
    def __init__(
        self,
        endpoint: Endpoint,
        *,
        env: Mapping[str, str],
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if endpoint.kind != "embedding":
            raise ModelRegistryError(f"{endpoint.alias!r} is not an embedding endpoint")
        self._api_key = endpoint_api_key(endpoint, env)
        super().__init__(client)
        self._endpoint = endpoint

    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        response = await self.request(
            "POST",
            "/embeddings",
            base_url=self._endpoint.base_url,
            api_key=self._api_key,
            schema=_EmbeddingBody,
            timeout_s=self._endpoint.timeout_s,
            body={"model": self._endpoint.model_name, "input": list(texts)},
        )
        rows = sorted(response.data, key=lambda row: row.index)
        if len(rows) != len(texts) or any(i != row.index for i, row in enumerate(rows)):
            raise ModelError("Invalid embedding indices")
        dimension = len(rows[0].embedding)
        if any(len(row.embedding) != dimension for row in rows):
            raise ModelError("Inconsistent embedding dimensions")
        return [tuple(row.embedding) for row in rows]


async def fetch_supported_parameters(
    base_url: str, api_key: str | None, client: httpx.AsyncClient
) -> dict[str, frozenset[str]]:
    response = await _OpenAIHTTP(client).request(
        "GET", "/models", base_url=base_url, api_key=api_key, schema=_ModelsBody
    )
    return {model.id: frozenset(model.supported_parameters) for model in response.data}


@dataclass(slots=True)
class ModelPorts:
    text: ModelPort
    vision: VisionModelPort
    embedder: EmbeddingPort | None
    _http: _OpenAIHTTP

    async def aclose(self) -> None:
        await self._http.aclose()


def build_model_ports(
    registry: ModelRegistry,
    *,
    env: Mapping[str, str],
    store: ObjectStorePort,
    client: httpx.AsyncClient | None = None,
) -> ModelPorts:
    embeddings: dict[str, Endpoint] = {}
    for endpoint in registry.endpoints.values():
        endpoint_api_key(endpoint, env)
        if endpoint.kind == "embedding":
            embeddings[endpoint.alias] = endpoint
    embedding = embeddings.get("embedding-main") or next(iter(embeddings.values()), None)

    http = _OpenAIHTTP(client)
    return ModelPorts(
        text=OpenAIChatModel(registry, env=env, client=http.client),
        vision=OpenAIVisionModel(registry, env=env, store=store, client=http.client),
        embedder=OpenAIEmbedder(embedding, env=env, client=http.client)
        if embedding is not None
        else None,
        _http=http,
    )
