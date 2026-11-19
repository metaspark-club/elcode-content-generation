"""Versioned prompt loading and provenance (doc 12 §3.1, §3.3, §12.4)."""

import hashlib
import json
import logging
import re
from pathlib import Path

import pytest

from content_gen.prompts.registry import (
    DEFAULT_LIBRARY_DIR,
    DEFAULT_LOCK_PATH,
    DEFAULT_SCHEMAS_DIR,
    PromptRegistry,
    PromptRegistryError,
)

_PROMPT = '''prompt_id = "x.y"
version = "1.0.0"
agent = "C3"
model_alias = "text-main"
reasoning = false
output_schema = "operations/generate_captions.result.schema.json#/$defs/candidate"
renderers = { "brand_identity" = "1.0.0" }
changelog = "Initial version."

[sampling]
temperature = 0.85
top_p = 0.95
max_tokens = 1200

[system]
text = "Write caption proposals."

[user]
template = """{brand_identity}
Write a caption.
Return JSON only.
"""
'''


def _write_prompt(library: Path, text: str, directory: str = "x.y", version: str = "1.0.0") -> None:
    path = library / directory / f"{version}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


@pytest.mark.parametrize(
    ("text", "directory", "lock_entry", "error"),
    [
        pytest.param('prompt_id = "', "x.y", None, "TOML", id="doc 12 §3.1: bad TOML"),
        pytest.param(
            _PROMPT.replace('model_alias = "text-main"\n', ""),
            "x.y",
            None,
            "model_alias",
            id="doc 12 §3.1: missing key",
        ),
        pytest.param(
            _PROMPT.replace('version = "1.0.0"', 'version = "1.0.1"'),
            "x.y",
            None,
            "filename",
            id="doc 12 §3.1: version differs from filename",
        ),
        pytest.param(
            _PROMPT.replace('version = "1.0.0"', 'version = "01.0.0"'),
            "x.y",
            None,
            "semver",
            id="doc 12 §3.1: bad semver",
        ),
        pytest.param(
            _PROMPT.replace('agent = "C3"', 'agent = "C10"'),
            "x.y",
            None,
            "agent",
            id="doc 12 §3.1: bad agent",
        ),
        pytest.param(
            _PROMPT, "x.z", None, "directory", id="doc 12 §3.1: directory differs from id"
        ),
        pytest.param(
            _PROMPT.replace("generate_captions.result", "missing.result"),
            "x.y",
            None,
            "schema file",
            id="doc 12 §3.1: missing schema file",
        ),
        pytest.param(
            _PROMPT.replace("#/$defs/candidate", "#/$defs/missing"),
            "x.y",
            None,
            "JSON pointer",
            id="doc 12 §3.1: bad JSON pointer",
        ),
        pytest.param(
            _PROMPT.replace(
                "Write a caption.\nReturn JSON only.", "Write a caption. Return JSON only."
            ),
            "x.y",
            None,
            "Return JSON only.",
            id="doc 12 §3.3: missing final reminder line",
        ),
        pytest.param(
            _PROMPT.replace("Write caption proposals.", "Write for {brand_identity}."),
            "x.y",
            None,
            "placeholder",
            id="doc 12 §3.3: system placeholder",
        ),
        pytest.param(
            _PROMPT.replace("0.85", "2.01"),
            "x.y",
            None,
            "temperature",
            id="doc 12 §3.1: sampling temperature out of range",
        ),
        pytest.param(
            _PROMPT,
            "x.y",
            "x.y@1.0.0",
            "bump the version",
            id="doc 12 §12.4: changed locked prompt",
        ),
        pytest.param(
            _PROMPT,
            "x.y",
            "x.y@0.9.0",
            "x.y@0.9.0",
            id="doc 12 §12.4: removed locked prompt",
        ),
    ],
)
def test_load_errors(
    tmp_path: Path, text: str, directory: str, lock_entry: str | None, error: str
) -> None:
    _write_prompt(tmp_path, text, directory)
    lock_path = None
    if lock_entry is not None:
        lock_path = tmp_path / "LOCK.json"
        checksums = {"x.y@1.0.0": hashlib.sha256(_PROMPT.encode()).hexdigest()}
        checksums[lock_entry] = "0" * 64
        lock_path.write_text(json.dumps(checksums), encoding="utf-8")

    with pytest.raises(PromptRegistryError, match=re.escape(error)):
        PromptRegistry.load(tmp_path, DEFAULT_SCHEMAS_DIR, lock_path)


@pytest.mark.parametrize(
    ("lookup", "expected"),
    [
        pytest.param("x.y@1.0.0", "x.y@1.0.0", id="doc 12 §3.1: exact version"),
        pytest.param("x.y", "x.y@1.10.0", id="doc 12 §3.1: latest is numeric"),
        pytest.param("x.y@2.0.0", None, id="doc 12 §3.1: unknown reference"),
    ],
)
def test_resolution(tmp_path: Path, lookup: str, expected: str | None) -> None:
    for version in ("1.0.0", "1.9.0", "1.10.0"):
        _write_prompt(
            tmp_path,
            _PROMPT.replace('version = "1.0.0"', f'version = "{version}"'),
            version=version,
        )
    registry = PromptRegistry.load(tmp_path, DEFAULT_SCHEMAS_DIR)

    if expected is None:
        with pytest.raises(PromptRegistryError, match=re.escape(lookup)):
            registry.resolve(lookup)
    elif "@" in lookup:
        assert registry.resolve(lookup).ref == expected
    else:
        assert registry.latest(lookup).ref == expected


def test_resolution_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Issue #51 Done when: each resolution logs the resolved artifact's provenance."""
    _write_prompt(tmp_path, _PROMPT.replace("\n", "\r\n"))
    registry = PromptRegistry.load(tmp_path, DEFAULT_SCHEMAS_DIR)

    with caplog.at_level(logging.INFO, logger="content_gen.prompts"):
        registry.resolve("x.y@1.0.0")

    (record,) = caplog.records
    assert record.name == "content_gen.prompts"
    assert record.levelno == logging.INFO
    assert record.getMessage() == "prompt resolved"
    assert vars(record)["prompt_id"] == "x.y"
    assert vars(record)["prompt_version"] == "1.0.0"
    assert vars(record)["prompt_ref"] == "x.y@1.0.0"
    assert vars(record)["prompt_content_hash"] == hashlib.sha256(_PROMPT.encode()).hexdigest()


def test_real_library_matches_lock() -> None:
    """Doc 12 §12.4: checked-in versions must match their lock hashes."""
    registry = PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR, DEFAULT_LOCK_PATH)

    assert registry.refs() == sorted(json.loads(DEFAULT_LOCK_PATH.read_bytes()))
