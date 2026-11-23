"""Opt-in smoke checks for a configured OpenAI-compatible model service."""

import argparse
import asyncio
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from content_gen.adapters.real.openai_compat import (
    OpenAIChatModel,
    OpenAIEmbedder,
    endpoint_api_key,
    fetch_supported_parameters,
)
from content_gen.ports.model import ChatMessage, ModelCall, ModelError
from content_gen.ports.registry import ModelRegistry, ModelRegistryError


class _SmokeAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: Literal[True]


async def _models(
    registry: ModelRegistry, env: Mapping[str, str], client: httpx.AsyncClient
) -> None:
    listings: dict[tuple[str, str | None], dict[str, frozenset[str]]] = {}
    for endpoint in registry.endpoints.values():
        key = endpoint_api_key(endpoint, env)
        server = (endpoint.base_url.rstrip("/"), key)
        if server not in listings:
            listings[server] = await fetch_supported_parameters(server[0], key, client)
        supported = listings[server].get(endpoint.model_name)
        label = f"{endpoint.alias} ({endpoint.model_name})"
        if supported is None:
            print(f"warning: {label} is missing from /models", file=sys.stderr)
            continue
        print(f"{label}: {', '.join(sorted(supported)) or 'no advertised parameters'}")
        expected: set[str] = set()
        if endpoint.kind != "embedding":
            if endpoint.json_mode == "json_schema":
                expected.add("structured_outputs")
            elif endpoint.json_mode == "json_object":
                expected.add("response_format")
            if endpoint.supports_reasoning:
                expected.add("reasoning")
        if missing := expected - supported:
            print(
                f"warning: {label} does not advertise {', '.join(sorted(missing))}", file=sys.stderr
            )


async def _chat(
    registry: ModelRegistry, alias: str, env: Mapping[str, str], client: httpx.AsyncClient
) -> None:
    endpoint = registry.endpoint(alias)
    call = ModelCall(
        agent="smoke",
        prompt_ref="smoke@1.0.0",
        model_alias=alias,
        model_name=endpoint.model_name,
        temperature=0.0,
        top_p=1.0,
        max_tokens=64,
        seed=None,
        reasoning=False,
        output_schema="smoke_answer",
        provider=endpoint.provider,
    )
    adapter = OpenAIChatModel(registry, env=env, client=client)
    response = await adapter.chat(
        call,
        [ChatMessage("user", 'Return only the JSON object {"ok": true}.')],
        _SmokeAnswer.model_json_schema(),
    )
    try:
        _SmokeAnswer.model_validate_json(response.content)
    except ValidationError:
        raise ModelError("Smoke response failed structured validation") from None
    usage = response.usage
    print(
        f"model={response.model_name} latency_ms={response.latency_ms} "
        f"prompt_tokens={usage.prompt_tokens} completion_tokens={usage.completion_tokens} "
        f"cost={usage.cost if usage.cost is not None else 'unavailable'}"
    )


async def _run(args: argparse.Namespace, env: Mapping[str, str]) -> None:
    registry = ModelRegistry.from_toml(args.config)
    async with httpx.AsyncClient() as client:
        if args.command == "models":
            await _models(registry, env, client)
        elif args.command == "chat":
            await _chat(registry, args.alias, env, client)
        else:
            endpoint = registry.endpoint(args.alias)
            embedder = OpenAIEmbedder(endpoint, env=env, client=client)
            (vector,) = await embedder.embed(["SovereignEG smoke check"])
            print(f"model={endpoint.model_name} dimensions={len(vector)}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="smoke", description="Check configured model endpoints")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("models", "Compare configured capabilities with /models"),
        ("chat", "Send a small structured chat request"),
        ("embed", "Send a small embedding request"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--config", required=True, type=Path)
        if name != "models":
            command.add_argument("--alias", required=True)
    args = parser.parse_args(argv)
    env = os.environ
    if not env.get("SOVEREIGN_API_KEY", "").strip():
        print("smoke: set SOVEREIGN_API_KEY to run this command", file=sys.stderr)
        return 2
    try:
        asyncio.run(_run(args, env))
    except (ModelRegistryError, ModelError) as exc:
        print(f"smoke: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
