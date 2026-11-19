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
            _TEXT.replace("http://", "ftp://"), "base_url must be an HTTP(S) URL", id="url-scheme"
        ),
        pytest.param(
            _TEXT.replace("localhost:8001", "localhost:bad"),
            "base_url must be an HTTP(S) URL",
            id="url-port",
        ),
        pytest.param(_TEXT + _C1 + "temperature = 2.1\n", "temperature", id="sampling-range"),
    ],
)
def test_load_errors(tmp_path: Path, config: str, error: str) -> None:
    """Decision #9: reject unsafe routing and invalid sampling at config load."""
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
    """Decision #33: the example explicitly binds every agent to its reasoning policy."""
    root = Path(__file__).resolve().parents[3]
    registry = ModelRegistry.from_toml(root / "config" / "models.example.toml")
    agents = [*(f"C{i}" for i in range(10)), *(f"V{i}" for i in range(5)), "R1"]
    assert {agent: binding.reasoning for agent, binding in registry.bindings.items()} == {
        agent: agent in {"C1", "V1", "C6"} for agent in agents
    }
