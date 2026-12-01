"""Model routing and sampling (decision #9) and reasoning policy (decision #33)."""

from dataclasses import replace
from pathlib import Path

import pytest

from content_gen.ports import ModelCall, ModelRegistry, ModelRegistryError
from content_gen.prompts.registry import PromptVersion, Sampling

_TEXT = """\
[[endpoints]]
alias = "text-main"
kind = "text"
base_url = "http://localhost:8001/v1"
model_name = "text-model"
supports_guided_json = true
supports_reasoning = true
timeout_s = 30.0
"""
_C1 = '\n[[agents]]\nagent = "C1"\n'
_CALL = ModelCall(
    agent="C1",
    prompt_ref="caption.plan@1.0.0",
    model_alias="text-main",
    model_name="text-model",
    temperature=0.7,
    top_p=0.9,
    max_tokens=1000,
    seed=123,
    reasoning=True,
    provider="openai-compatible",
)


def _load(tmp_path: Path, config: str) -> ModelRegistry:
    path = tmp_path / "models.toml"
    path.write_text(config, encoding="utf-8")
    return ModelRegistry.from_toml(path)


@pytest.mark.parametrize(
    ("config", "error"),
    [
        pytest.param(
            _TEXT + _C1 + 'model_alias = "missing"\n',
            "unknown endpoint alias 'missing'",
            id="unknown-alias",
        ),
        pytest.param(_TEXT + _TEXT, "duplicate endpoint alias 'text-main'", id="duplicate-alias"),
        pytest.param(_TEXT + _C1 + _C1, "duplicate agent binding 'C1'", id="duplicate-agent"),
        pytest.param(_TEXT + _C1.replace("C1", "C10"), "C10", id="invalid-agent"),
        pytest.param(
            _TEXT + _C1.replace("C1", "V3") + 'model_alias = "text-main"\n',
            "V3 requires a vision endpoint",
            id="endpoint-kind",
        ),
        pytest.param(
            _TEXT.replace('kind = "text"', 'kind = "embedding"')
            + _C1
            + 'model_alias = "text-main"\n',
            "C1 requires a text endpoint; 'text-main' is embedding",
            id="embedding-cannot-bind-agent",
        ),
        pytest.param(
            _TEXT.replace("http://", "ftp://"), "base_url must be an HTTP(S) URL", id="url-scheme"
        ),
        pytest.param(
            _TEXT.replace("localhost:8001", "localhost:bad"),
            "base_url must be an HTTP(S) URL",
            id="url-port",
        ),
        pytest.param(_TEXT + _C1 + "temperature = 2.1\n", "temperature", id="sampling-range"),
        pytest.param(
            _TEXT + "max_tokens_headroom = -1\n",
            "Input should be greater than or equal to 0",
            id="headroom-negative-rejected",
        ),
    ],
)
def test_load_errors(tmp_path: Path, config: str, error: str) -> None:
    """#9 / #89 / #176: reject incompatible routing and invalid token budgets at config load."""
    with pytest.raises(ModelRegistryError) as exc:
        _load(tmp_path, config)
    assert error in str(exc.value)


@pytest.mark.parametrize(
    ("config", "agent", "expected"),
    [
        pytest.param(_TEXT, "C1", _CALL, id="prompt-defaults"),
        pytest.param(
            _TEXT
            + "\n"
            + _TEXT.replace("text-main", "text-alt").replace("text-model", "alt-model")
            + _C1
            + 'model_alias = "text-alt"\ntemperature = 0.0\n',
            "C1",
            replace(_CALL, model_alias="text-alt", model_name="alt-model", temperature=0.0),
            id="partial-binding",
        ),
        pytest.param(
            _TEXT.replace("supports_reasoning = true", "supports_reasoning = false"),
            "C1",
            replace(_CALL, reasoning=False),
            id="unsupported-reasoning",
        ),
        pytest.param(
            _TEXT + _C1 + "reasoning = false\n",
            "C1",
            replace(_CALL, reasoning=False),
            id="explicit-false",
        ),
        pytest.param(
            _TEXT + _C1.replace("C1", "V3") + "reasoning = false\n",
            "V3",
            "V3 requires a vision endpoint",
            id="vision-binding-inherits-text-alias",
        ),
    ],
)
def test_resolve_call(tmp_path: Path, config: str, agent: str, expected: ModelCall | str) -> None:
    """Decisions #9 and #33: merge each override and respect endpoint capabilities."""
    registry = _load(tmp_path, config)
    prompt = PromptVersion(
        prompt_id="caption.plan",
        version="1.0.0",
        agent=agent,
        model_alias="text-main",
        reasoning=True,
        output_schema="context_snapshot.schema.json",
        renderers={},
        changelog="Initial version.",
        sampling=Sampling(0.7, 0.9, 1000, seed=123),
        system_text="Plan captions.",
        user_template="Return JSON only.",
        content_hash="example",
    )
    if isinstance(expected, str):
        with pytest.raises(ModelRegistryError) as exc:
            registry.resolve_call(prompt)
        assert expected in str(exc.value)
    else:
        assert registry.resolve_call(prompt) == expected


def test_example_config() -> None:
    """#33 / #89: the example binds agent reasoning and derives the guided JSON mode."""
    root = Path(__file__).resolve().parents[3]
    registry = ModelRegistry.from_toml(root / "config" / "models.example.toml")
    agents = [*(f"C{i}" for i in range(10)), *(f"V{i}" for i in range(5)), "R1"]
    assert {agent: binding.reasoning for agent, binding in registry.bindings.items()} == {
        agent: agent in {"C1", "V1", "C6"} for agent in agents
    }
    assert registry.endpoint("text-main").json_mode == "json_schema"


@pytest.mark.parametrize(
    ("options", "guided_json", "expected"),
    [
        pytest.param(
            'provider = "sovereigneg"\napi_key_env = "SOVEREIGN_API_KEY"\n'
            'json_mode = "json_object"\nreasoning_request = {reasoning_effort = "low"}\n',
            True,
            (
                "sovereigneg",
                "SOVEREIGN_API_KEY",
                "json_object",
                {"reasoning_effort": "low"},
                None,
                0,
            ),
            id="sovereign-endpoint-options",
        ),
        pytest.param(
            "", False, ("openai-compatible", None, "none", None, None, 0), id="legacy-json-mode"
        ),
        pytest.param(
            "",
            True,
            ("openai-compatible", None, "json_schema", None, None, 0),
            id="defaults-unchanged",
        ),
    ],
)
def test_endpoint_options(
    tmp_path: Path, options: str, guided_json: bool, expected: tuple[object, ...]
) -> None:
    """#89 / #161 / #176: expose provider options and preserve existing config defaults."""
    config = _TEXT if guided_json else _TEXT.replace("guided_json = true", "guided_json = false")
    endpoint = _load(tmp_path, config + options).endpoint("text-main")
    assert (
        endpoint.provider,
        endpoint.api_key_env,
        endpoint.json_mode,
        endpoint.reasoning_request,
        endpoint.reasoning_off_request,
        endpoint.max_tokens_headroom,
    ) == (expected)
