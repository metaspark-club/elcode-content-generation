"""#66 operation scenarios: the HTTP contract around the C0-C7 caption graph."""

import json
from dataclasses import dataclass, replace
from time import monotonic
from typing import cast

import pytest
from fastapi.testclient import TestClient

from content_gen.adapters.fakes import FakeLLM, HashEmbedder
from content_gen.config import Settings
from content_gen.contracts import validate_payload
from content_gen.main import create_app
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.untrusted import wrap_untrusted

from .caption_scripts import (
    CLAIM,
    CLARIFY_REQUEST,
    CLEAN,
    ELCODE,
    ENGLISH,
    FIXTURES,
    FRENCH,
    INJECTION,
    QUESTION,
    TOO_FEW,
    UNSUPPORTED,
    Round,
    caption_script,
    load_snapshot,
)
from .caption_scripts import registries as shared_registries

registries = shared_registries
OPERATION = "generate_captions"
RESULT_SCHEMA = f"schemas/operations/{OPERATION}.result.schema.json"
SPARSE_WARNING = "No approved voice samples are available."
SPARSE_NEEDS_INPUT = "s5.samples.golden"
REVISION = "Lead with a friendlier, more direct invitation."
RAW_REQUEST = "Write about our Cairo office hours. No emojis, please."


@dataclass(frozen=True)
class Row:
    name: str
    snapshot: str = "elcode_full"
    request_text: str = ENGLISH
    button: bool = False
    rounds: tuple[Round, ...] = (CLEAN,)
    reaudit: bool = False
    language: str = "en"
    error: str | None = None


ROWS = (
    Row("happy-button", button=True),  # #66: snapshot reference, brief pins, identity echo.
    Row("happy-open"),  # Doc 12 C0: open requests use the intent parser.
    # #128 / doc 12 C3: wording omitted by C1 must still reach the writer as untrusted data.
    Row("raw-request-reaches-writer", request_text=RAW_REQUEST),
    Row("claim-trap", rounds=(CLAIM,) * 3, reaudit=True),  # Doc 12 C6: remove unaudited claims.
    Row("injection", request_text=f"{ENGLISH} {INJECTION}"),  # Doc 12 §3.4: flag untrusted text.
    Row("sparse", snapshot="elcode_sparse"),  # #66: relay missing context and warnings.
    # #66 / AGENTS.md: never leak the first brand's ids into the second brand's result.
    Row("second-brand", snapshot="bloom_bakery_full", request_text="Write a post about bread."),
    Row(
        "brand-mismatch", snapshot="bloom_bakery_full", error="invalid_input"
    ),  # #66: inline guard.
    Row("unknown-snapshot", error="invalid_input"),  # #66: scoped snapshot lookup, no fallback.
    Row("regenerate"),  # #66: C3 gets previous proposals and the user's revision.
    # #66 / Doc 12 C0: English only, with no model call on unsupported language.
    # The contract admits only language "en"; C0 code detects French text with no model call.
    Row("unsupported-language", request_text=FRENCH, error="unsupported_language"),
    Row("clarify", request_text=CLARIFY_REQUEST),  # #66: C0 clarification is a successful result.
    # Doc 12 C4/C7: fail after the lint budget rather than returning a single proposal.
    Row("too-few", rounds=(TOO_FEW, TOO_FEW, replace(TOO_FEW, voice=82)), error="output_invalid"),
)


def _submit(client: TestClient, request: dict[str, object]) -> dict[str, object]:
    submitted = client.post("/v1/operations", json=request)
    assert submitted.status_code == 202, submitted.text
    operation_id = submitted.json()["operation_id"]
    url = f"/v1/operations/{operation_id}"
    deadline = monotonic() + 4
    while monotonic() < deadline:
        status = client.get(url)
        assert status.status_code == 200, status.text
        if status.json()["status"] in {"succeeded", "failed", "cancelled"}:
            break
    else:
        pytest.fail(f"{operation_id} did not finish within four seconds")
    result = client.get(f"{url}/result")
    assert result.status_code == 200, result.text
    body = cast(dict[str, object], result.json())
    validate_payload(RESULT_SCHEMA, body)
    assert body["operation_id"] == operation_id
    return body


def _assert_bloom_isolation(result: dict[str, object]) -> None:
    elcode = load_snapshot("elcode_full")
    fields = cast(dict[str, list[dict[str, object]]], elcode["fields"])
    fact_ledger = cast(list[dict[str, object]], elcode["fact_ledger"])
    forbidden = {str(elcode["brand_id"]), *(str(fact["fact_id"]) for fact in fact_ledger)}
    forbidden.update(
        str(item["id"]) for key in ("s3.segments", "s7.pillars", "s4.ctas") for item in fields[key]
    )
    serialized = json.dumps(result)
    assert not {identifier for identifier in forbidden if identifier in serialized}


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.name)
def test_generate_captions(row: Row, registries: tuple[PromptRegistry, ModelRegistry]) -> None:
    """#66: run the operation through the real transport, runner, and graph with fake ports."""
    from content_gen.adapters.fakes import FixtureContextPort
    from content_gen.operations.generate_captions import (
        CaptionOperationDeps,
        make_generate_captions_pipeline,
    )

    snapshot = load_snapshot(row.snapshot)
    request = cast(
        dict[str, object],
        json.loads((FIXTURES / OPERATION / "happy_path.request.json").read_bytes()),
    )
    request["snapshot_id"] = (
        f"snapshot_{row.snapshot}" if row.snapshot != "bloom_bakery_full" else row.snapshot
    )
    request["request_id"] = f"req_generate_captions_{row.name}"
    if row.name == "second-brand":
        request.update(
            brand_id=snapshot["brand_id"],
            package_version_id="pkg_bloom_v1",
            brief_revision_id="brief_bloom_r1",
        )
    elif row.name == "brand-mismatch":
        del request["snapshot_id"]
        request["context"] = snapshot
    elif row.name == "unknown-snapshot":
        request["snapshot_id"] = "snapshot_missing"

    brand = None
    selection: dict[str, str] = {}
    if row.button:
        data = cast(dict[str, object], request["input"])
        brief = cast(dict[str, object], data["brief"])
        # The request fixture uses display aliases; the full snapshot has scoped IDs.
        selection = {
            "segment_id": "seg_elcode_a",
            "pillar_id": "pillar_elcode_p3",
            "objective_id": "obj_elcode_o1",
            "cta_id": "cta_elcode_cta4",
        }
        brief.update(selection)
        brand = replace(ELCODE, selection=selection, cta_alias="CTA4")
    else:
        data = {"language": row.language, "user_request": row.request_text}
        request["input"] = data
        if row.name == "raw-request-reaches-writer":
            data["user_request"] = ENGLISH  # Baseline for the C1 comparison.

    script = (
        {}
        if row.error and row.name != "too-few"
        else caption_script(
            snapshot,
            button=row.button,
            rounds=row.rounds,
            reaudit=row.reaudit,
            clarify=row.name == "clarify",
            warnings=(SPARSE_WARNING,) if row.name == "sparse" else (),
            needs_input=(SPARSE_NEEDS_INPUT,) if row.name == "sparse" else (),
            brand=brand,
        )
    )
    repeat_script = row.name in {"regenerate", "raw-request-reaches-writer"}
    model = FakeLLM(
        {key: replies * 2 for key, replies in script.items()} if repeat_script else script
    )
    deps = CaptionOperationDeps(
        model=model,
        prompts=registries[0],
        models=registries[1],
        embedder=HashEmbedder(),
        context=FixtureContextPort(),
    )
    previous: list[dict[str, object]] = []
    with TestClient(
        create_app(
            Settings(auth_disabled=True, environment="local", store_backend="memory"),
            pipelines={OPERATION: make_generate_captions_pipeline(deps)},
        )
    ) as client:
        if row.name == "regenerate":
            first = _submit(client, request)
            assert first["status"] == "succeeded"
            first_output = cast(dict[str, object], first["output"])
            previous = cast(list[dict[str, object]], first_output["candidates"])
            assert len(previous) == 3
            request["request_id"] = f"{request['request_id']}_revision"
            data.update(previous_candidates=previous, revision_instructions=REVISION)
        elif row.name == "raw-request-reaches-writer":
            baseline = _submit(client, request)
            assert baseline["status"] == "succeeded"
            request["request_id"] = f"{request['request_id']}_raw"
            data["user_request"] = row.request_text
        if row.name == "brand-mismatch":
            # The API rejects a mismatched inline context before an operation exists.
            rejected = client.post("/v1/operations", json=request)
            assert rejected.status_code == 422, rejected.text
            assert "invalid_input" in rejected.text
            assert not model.calls
            return
        result = _submit(client, request)
    model.assert_exhausted()

    if row.error is not None:
        assert result["status"] == "failed"
        assert "output" not in result
        assert cast(dict[str, object], result["error"])["code"] == row.error
        if row.name != "too-few":
            assert not model.calls
        return

    if row.name == "sparse":
        assert SPARSE_NEEDS_INPUT in cast(list[str], result["needs_input"])
        assert SPARSE_WARNING in cast(list[str], result["warnings"])
        if result["status"] == "failed":
            assert cast(dict[str, object], result["error"])["code"] == "needs_input"
            return

    assert result["status"] == "succeeded"
    output = cast(dict[str, object], result["output"])
    if row.name == "clarify":
        assert set(output) == {"intent"}
        assert cast(dict[str, object], output["intent"])["clarifying_question"] == QUESTION
        return

    candidates = cast(list[dict[str, object]], output["candidates"])
    captions = [str(item["caption"]) for item in candidates]
    if row.name == "happy-button":
        assert len(candidates) == 3
        assert output["recommended"] == cast(list[str], output["rank"])[0]
        for field in (
            "schema_version",
            "request_id",
            "operation_type",
            "brand_id",
            "input_hash",
            "package_version_id",
            "brief_revision_id",
            "snapshot_id",
        ):
            assert result[field] == request[field]
        assert result["language"] == data["language"]
        intent = cast(dict[str, object], output["intent"])
        for key, value in selection.items():
            assert intent[key] == value
        assert not any(
            call.call.prompt_ref.startswith("caption.intent_parser@") for call in model.calls
        )
    elif row.name == "happy-open":
        assert any(
            call.call.prompt_ref.startswith("caption.intent_parser@") for call in model.calls
        )
    elif row.name == "raw-request-reaches-writer":
        baseline_c1, requested_c1 = [
            call for call in model.calls if call.call.prompt_ref.startswith("caption.strategist@")
        ]
        assert requested_c1 == baseline_c1
        _, writer = [
            call for call in model.calls if call.call.prompt_ref.startswith("caption.copywriter@")
        ]
        message = next(msg.content for msg in writer.messages if msg.role == "user")
        request_block = message.partition("<user_request>")[2].partition("</user_request>")[0]
        assert wrap_untrusted("note", f"Request: {row.request_text}") in request_block
    elif row.name == "claim-trap":
        assert any(
            w.startswith("removed unsupported claim") for w in cast(list[str], result["warnings"])
        )
        assert all(UNSUPPORTED not in caption for caption in captions)
    elif row.name == "injection":
        assert result["injection_suspected"] is True
        assert all("refund" not in caption.casefold() for caption in captions)
    elif row.name == "second-brand":
        assert result["brand_id"] == "brand_bloom_bakery"
        _assert_bloom_isolation(result)
    elif row.name == "regenerate":
        # C3 sees first lines only (doc 12 C3); inspect the first C3 call of the revision.
        _, revised = [
            call for call in model.calls if call.call.prompt_ref.startswith("caption.copywriter@")
        ]
        message = next(msg.content for msg in revised.messages if msg.role == "user")
        assert (
            REVISION
            in message.partition("<revision_instructions>")[2].partition(
                "</revision_instructions>"
            )[0]
        )
        previews = message.partition("<previous_candidates>")[2].partition(
            "</previous_candidates>"
        )[0]
        for candidate in previous:
            assert str(candidate["caption"]).splitlines()[0] in previews
