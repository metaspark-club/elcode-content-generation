"""Load versioned prompt artifacts and verify their provenance lock."""

import hashlib
import json
import logging
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

DEFAULT_LIBRARY_DIR = Path(__file__).resolve().parent / "library"
DEFAULT_SCHEMAS_DIR = DEFAULT_LIBRARY_DIR.parents[3] / "contracts" / "schemas"
DEFAULT_LOCK_PATH = DEFAULT_LIBRARY_DIR / "LOCK.json"

_LOGGER = logging.getLogger("content_gen.prompts")
_PROMPT_ID = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+")
_AGENT = re.compile(r"C[0-9]|V[0-4]|R1")
_SEMVER = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_LOCK = TypeAdapter(dict[str, str])


@dataclass(frozen=True, slots=True)
class Sampling:
    temperature: float
    top_p: float
    max_tokens: int
    seed: int | None = None


@dataclass(frozen=True, slots=True)
class PromptVersion:
    prompt_id: str
    version: str
    agent: str
    model_alias: str
    reasoning: bool
    output_schema: str
    renderers: Mapping[str, str]
    changelog: str
    sampling: Sampling
    system_text: str
    user_template: str
    content_hash: str
    output_schema_ref: str | None = None

    @property
    def ref(self) -> str:
        return f"{self.prompt_id}@{self.version}"


class PromptRegistryError(Exception):
    """A prompt artifact, reference, or lock is invalid."""


class _StrictTable(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _SamplingTable(_StrictTable):
    temperature: float = Field(ge=0, le=2)
    top_p: float = Field(gt=0, le=1)
    max_tokens: int = Field(gt=0)
    seed: int | None = None


class _SystemTable(_StrictTable):
    text: str


class _UserTable(_StrictTable):
    template: str


class _PromptFile(_StrictTable):
    prompt_id: str
    version: str
    agent: str
    model_alias: str
    reasoning: bool
    output_schema: str
    renderers: dict[str, str]
    changelog: str
    sampling: _SamplingTable
    system: _SystemTable
    user: _UserTable


def _prompt_files(library_dir: Path) -> list[Path]:
    if not library_dir.is_dir():
        raise PromptRegistryError(f"{library_dir}: prompt library directory not found")
    files = sorted(library_dir.rglob("*.toml", case_sensitive=True))
    for path in files:
        if len(path.relative_to(library_dir).parts) != 2:
            raise PromptRegistryError(f"{path}: expected <prompt_id>/<semver>.toml in the library")
    return files


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise PromptRegistryError(f"{path}: could not read file: {exc}") from exc


def _content_hash(content: bytes) -> str:
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def compute_lock(library_dir: Path) -> dict[str, str]:
    """Hash the on-disk prompt versions, keyed by the references in their paths."""
    entries = {
        f"{path.parent.name}@{path.stem}": _content_hash(_read_bytes(path))
        for path in _prompt_files(library_dir)
    }
    return dict(sorted(entries.items()))


def check_lock(lock_path: Path, current: Mapping[str, str], *, updating: bool = False) -> None:
    """Verify locked versions, allowing only new refs when updating."""
    try:
        content = lock_path.read_bytes()
    except FileNotFoundError as exc:
        if updating:
            return
        raise PromptRegistryError(f"{lock_path}: lock file not found (run --update)") from exc
    except OSError as exc:
        raise PromptRegistryError(f"{lock_path}: could not read lock: {exc}") from exc

    try:
        locked = _LOCK.validate_json(content, strict=True)
    except ValidationError as exc:
        raise PromptRegistryError(
            f"{lock_path}: expected a JSON object mapping refs to hashes"
        ) from exc

    errors = [
        f"{ref}: content hash changed; bump the version"
        for ref in sorted(current.keys() & locked.keys())
        if current[ref] != locked[ref]
    ]
    if not updating:
        errors.extend(
            f"{ref}: missing from lock (run --update)"
            for ref in sorted(current.keys() - locked.keys())
        )
    errors.extend(
        f"{ref}: locked prompt no longer exists (restore the version file)"
        for ref in sorted(locked.keys() - current.keys())
    )
    if errors:
        raise PromptRegistryError(f"{lock_path}:\n" + "\n".join(errors))


def _follow_pointer(document: object, pointer: str) -> None:
    """Check that an RFC 6901 JSON pointer identifies a value in the document."""
    if not pointer:
        return
    if not pointer.startswith("/") or re.search(r"~(?![01])", pointer):
        raise ValueError("invalid JSON pointer syntax")
    for part in pointer[1:].split("/"):
        token = part.replace("~1", "/").replace("~0", "~")
        if isinstance(document, dict):
            document = document[token]
        elif isinstance(document, list) and re.fullmatch(r"0|[1-9][0-9]*", token):
            document = document[int(token)]
        else:
            raise ValueError(f"cannot extract {token!r}")


def _check_schema(path: Path, schemas_dir: Path, schema_ref: str) -> str:
    if "\\" in schema_ref:
        raise PromptRegistryError(
            f"{path}: output_schema must use '/' separators, not backslashes: {schema_ref!r}"
        )
    name, separator, fragment = schema_ref.partition("#")
    relative_path = Path(name)
    try:
        if not name or relative_path.anchor:
            raise ValueError("must be relative to the schemas directory")
        schemas_dir = schemas_dir.resolve()
        schema_path = (schemas_dir / relative_path).resolve()
        if not schema_path.is_relative_to(schemas_dir):
            raise ValueError("must stay inside the schemas directory")
        if not schema_path.is_file():
            raise ValueError("file does not exist")
    except (OSError, RuntimeError, ValueError) as exc:
        raise PromptRegistryError(f"{path}: invalid schema file {name!r}: {exc}") from exc
    try:
        document = json.loads(schema_path.read_bytes())
    except (OSError, ValueError) as exc:
        raise PromptRegistryError(
            f"{path}: could not read JSON schema file {name!r}: {exc}"
        ) from exc
    if separator:
        try:
            _follow_pointer(document, unquote(fragment, errors="strict"))
        except (ValueError, KeyError, IndexError) as exc:
            raise PromptRegistryError(
                f"{path}: JSON pointer in {schema_ref!r} does not resolve"
            ) from exc
    schema_id = document.get("$id") if isinstance(document, dict) else None
    return f"{schema_id}{separator}{fragment}" if isinstance(schema_id, str) else schema_ref


def _load_prompt(path: Path, schemas_dir: Path) -> PromptVersion:
    content = _read_bytes(path)
    try:
        data = tomllib.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise PromptRegistryError(f"{path}: invalid TOML: {exc}") from exc
    try:
        prompt = _PromptFile.model_validate(data)
    except ValidationError as exc:
        raise PromptRegistryError(f"{path}: invalid prompt fields: {exc}") from exc

    if not _PROMPT_ID.fullmatch(prompt.prompt_id):
        raise PromptRegistryError(f"{path}: invalid prompt_id {prompt.prompt_id!r}")
    if not _SEMVER.fullmatch(prompt.version):
        raise PromptRegistryError(
            f"{path}: version {prompt.version!r} must be MAJOR.MINOR.PATCH semver"
        )
    if not _AGENT.fullmatch(prompt.agent):
        raise PromptRegistryError(f"{path}: agent must be C0-C9, V0-V4 or R1")
    if prompt.version != path.stem:
        raise PromptRegistryError(
            f"{path}: version {prompt.version!r} must match the filename stem"
        )
    if prompt.prompt_id != path.parent.name:
        raise PromptRegistryError(
            f"{path}: prompt_id {prompt.prompt_id!r} must match the directory name"
        )
    output_schema_ref = _check_schema(path, schemas_dir, prompt.output_schema)
    if prompt.user.template.rstrip().rpartition("\n")[2] != "Return JSON only.":
        raise PromptRegistryError(
            f'{path}: user.template must end with the line "Return JSON only."'
        )
    if "{" in prompt.system.text:
        raise PromptRegistryError(f"{path}: system.text must not contain placeholders ('{{')")

    return PromptVersion(
        prompt_id=prompt.prompt_id,
        version=prompt.version,
        agent=prompt.agent,
        model_alias=prompt.model_alias,
        reasoning=prompt.reasoning,
        output_schema=prompt.output_schema,
        output_schema_ref=output_schema_ref,
        renderers=MappingProxyType(prompt.renderers),
        changelog=prompt.changelog,
        sampling=Sampling(
            temperature=prompt.sampling.temperature,
            top_p=prompt.sampling.top_p,
            max_tokens=prompt.sampling.max_tokens,
            seed=prompt.sampling.seed,
        ),
        system_text=prompt.system.text,
        user_template=prompt.user.template,
        content_hash=_content_hash(content),
    )


def _semver_key(prompt: PromptVersion) -> tuple[int, ...]:
    return tuple(int(part) for part in prompt.version.split("."))


class PromptRegistry:
    def __init__(self, prompts: Mapping[str, PromptVersion]) -> None:
        self._prompts = dict(prompts)

    @classmethod
    def load(
        cls, library_dir: Path, schemas_dir: Path, lock_path: Path | None = None
    ) -> "PromptRegistry":
        prompts = {}
        for path in _prompt_files(library_dir):
            prompt = _load_prompt(path, schemas_dir)
            prompts[prompt.ref] = prompt
        if lock_path is not None:
            check_lock(lock_path, {ref: prompt.content_hash for ref, prompt in prompts.items()})
        return cls(prompts)

    def resolve(self, ref: str) -> PromptVersion:
        try:
            prompt = self._prompts[ref]
        except KeyError as exc:
            raise PromptRegistryError(f"{ref}: unknown prompt reference") from exc
        _LOGGER.info(
            "prompt resolved",
            extra={
                "prompt_id": prompt.prompt_id,
                "prompt_version": prompt.version,
                "prompt_ref": prompt.ref,
                "prompt_content_hash": prompt.content_hash,
            },
        )
        return prompt

    def latest(self, prompt_id: str) -> PromptVersion:
        versions = (prompt for prompt in self._prompts.values() if prompt.prompt_id == prompt_id)
        prompt = max(versions, key=_semver_key, default=None)
        if prompt is None:
            raise PromptRegistryError(f"{prompt_id}: unknown prompt id")
        return self.resolve(prompt.ref)

    def refs(self) -> list[str]:
        return sorted(self._prompts)
