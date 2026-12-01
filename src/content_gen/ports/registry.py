"""Resolve prompt defaults and agent overrides to a configured model endpoint."""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from content_gen.prompts.registry import PromptVersion

from .model import ModelCall

type EndpointKind = Literal["text", "vision", "embedding"]
type JsonMode = Literal["json_schema", "json_object", "none"]


@dataclass(frozen=True, slots=True)
class Endpoint:
    alias: str
    kind: EndpointKind
    base_url: str
    model_name: str
    supports_guided_json: bool
    supports_reasoning: bool
    timeout_s: float
    provider: str = "openai-compatible"
    api_key_env: str | None = None
    json_mode: JsonMode | None = None
    reasoning_request: dict[str, object] | None = None
    reasoning_off_request: dict[str, object] | None = None
    max_tokens_headroom: int = 0

    def __post_init__(self) -> None:
        if self.json_mode is None:
            object.__setattr__(
                self, "json_mode", "json_schema" if self.supports_guided_json else "none"
            )


@dataclass(frozen=True, slots=True)
class AgentBinding:
    agent: str
    model_alias: str | None = None
    reasoning: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None


class ModelRegistryError(Exception):
    """Model configuration or routing is invalid."""


class _StrictConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _EndpointConfig(_StrictConfig):
    alias: str
    kind: EndpointKind
    base_url: str
    model_name: str = Field(min_length=1, pattern=r"\S")
    supports_guided_json: bool
    supports_reasoning: bool
    timeout_s: float = Field(gt=0, allow_inf_nan=False)
    provider: str = "openai-compatible"
    api_key_env: str | None = None
    json_mode: JsonMode | None = None
    reasoning_request: dict[str, object] | None = None
    reasoning_off_request: dict[str, object] | None = None
    max_tokens_headroom: int = Field(default=0, ge=0)


class _AgentConfig(_StrictConfig):
    agent: str = Field(pattern=r"^(C[0-9]|V[0-4]|R1)$")
    model_alias: str | None = None
    reasoning: bool | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)


class _Config(_StrictConfig):
    endpoints: list[_EndpointConfig]
    agents: list[_AgentConfig] = Field(default_factory=list)


def _check_url(alias: str, base_url: str) -> None:
    try:
        url = urlsplit(base_url)
        _ = url.port  # raises ValueError for a malformed port such as "localhost:bad"
        if url.scheme in {"http", "https"} and url.hostname:
            return
    except ValueError as exc:
        raise ModelRegistryError(f"{alias}: base_url must be an HTTP(S) URL") from exc
    raise ModelRegistryError(f"{alias}: base_url must be an HTTP(S) URL")


def _check_kind(agent: str, endpoint: Endpoint) -> None:
    expected = "vision" if agent in {"V3", "V4"} else "text"
    if endpoint.kind != expected:
        raise ModelRegistryError(
            f"{agent} requires a {expected} endpoint; {endpoint.alias!r} is {endpoint.kind}"
        )


class ModelRegistry:
    def __init__(self, config: _Config) -> None:
        self._endpoints: dict[str, Endpoint] = {}
        self._bindings: dict[str, AgentBinding] = {}
        for row in config.endpoints:
            if row.alias in self._endpoints:
                raise ModelRegistryError(f"duplicate endpoint alias {row.alias!r}")
            _check_url(row.alias, row.base_url)
            self._endpoints[row.alias] = Endpoint(
                alias=row.alias,
                kind=row.kind,
                base_url=row.base_url,
                model_name=row.model_name,
                supports_guided_json=row.supports_guided_json,
                supports_reasoning=row.supports_reasoning,
                timeout_s=row.timeout_s,
                provider=row.provider,
                api_key_env=row.api_key_env,
                json_mode=row.json_mode,
                reasoning_request=row.reasoning_request,
                reasoning_off_request=row.reasoning_off_request,
                max_tokens_headroom=row.max_tokens_headroom,
            )
        for binding in config.agents:
            if binding.agent in self._bindings:
                raise ModelRegistryError(f"duplicate agent binding {binding.agent!r}")
            if binding.model_alias is not None:
                _check_kind(binding.agent, self.endpoint(binding.model_alias))
            self._bindings[binding.agent] = AgentBinding(
                agent=binding.agent,
                model_alias=binding.model_alias,
                reasoning=binding.reasoning,
                temperature=binding.temperature,
                top_p=binding.top_p,
                max_tokens=binding.max_tokens,
            )

    @classmethod
    def from_toml(cls, path: Path) -> "ModelRegistry":
        try:
            with path.open("rb") as config_file:
                return cls(_Config.model_validate(tomllib.load(config_file)))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, ValidationError) as exc:
            raise ModelRegistryError(f"{path}: invalid model config: {exc}") from exc

    @property
    def endpoints(self) -> Mapping[str, Endpoint]:
        return MappingProxyType(self._endpoints)

    @property
    def bindings(self) -> Mapping[str, AgentBinding]:
        """Configured overrides, before merging with prompts and endpoint capabilities."""
        return MappingProxyType(self._bindings)

    def endpoint(self, alias: str) -> Endpoint:
        try:
            return self._endpoints[alias]
        except KeyError as exc:
            raise ModelRegistryError(f"unknown endpoint alias {alias!r}") from exc

    def resolve_call(self, prompt: PromptVersion) -> ModelCall:
        override = self._bindings.get(prompt.agent) or AgentBinding(agent=prompt.agent)
        alias = override.model_alias if override.model_alias is not None else prompt.model_alias
        endpoint = self.endpoint(alias)
        # A prompt-supplied alias cannot be checked until the prompt is resolved.
        _check_kind(prompt.agent, endpoint)
        sampling = prompt.sampling
        reasoning = override.reasoning if override.reasoning is not None else prompt.reasoning
        return ModelCall(
            agent=prompt.agent,
            prompt_ref=prompt.ref,
            model_alias=endpoint.alias,
            model_name=endpoint.model_name,
            temperature=(
                override.temperature if override.temperature is not None else sampling.temperature
            ),
            top_p=override.top_p if override.top_p is not None else sampling.top_p,
            max_tokens=override.max_tokens
            if override.max_tokens is not None
            else sampling.max_tokens,
            seed=sampling.seed,
            reasoning=reasoning and endpoint.supports_reasoning,
            output_schema=prompt.output_schema_ref,
            provider=endpoint.provider,
        )
