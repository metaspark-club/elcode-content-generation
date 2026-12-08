"""#66 operation scenarios: the HTTP contract around the C0-C7 caption graph."""

import asyncio
import json
from dataclasses import dataclass, replace
from time import monotonic
from typing import cast
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from content_gen.adapters.fakes import FakeLLM, HashEmbedder, Reply
from content_gen.config import Settings
from content_gen.contracts.shared import validate_shared
from content_gen.main import create_app
from content_gen.operations.runner import OperationRunner, Pipeline, RunnerConfig
from content_gen.operations.serialization import result_body, status_body
from content_gen.operations.store import InMemoryOperationStore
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
    SUPPORTED,
    TOO_FEW,
    UNSUPPORTED,
    Round,
    caption_script,
    load_snapshot,
    pin_snapshot,
)
from .caption_scripts import registries as shared_registries

registries = shared_registries
OPERATION = "generate_captions"
WIRE_OPERATION = "content.generate_captions"
SPARSE_WARNING = "No approved voice samples are available."
SPARSE_NEEDS_INPUT = "s5.samples.golden"
REVISION = "Lead with a friendlier, more direct invitation."
RAW_REQUEST = "Write about our Cairo office hours. No emojis, please."
WITHHELD_SPONSOR = "The starter course has an unpublished sponsor"
REVISED_OPENING = "Start by asking what problem the work should solve."
BELIEF = "Software should fit the way people work."
TEAM_FACT = "ElCode assembles and coordinates a multidisciplinary team for a client."
TRIAL_CTA = "Book a trial session."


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
    brief_price: bool = False
    rejected_price: str | None = None
    invalid_audits: tuple[str, ...] = ()


ROWS = (
    Row("happy-button", button=True),  # #66: snapshot reference, brief pins, identity echo.
    # C6 hosted-model regression: an approved invitation must survive a false offer verdict.
    Row("approved-cta-audit", button=True),
    Row("approved-cta-audit-recovery", button=True, invalid_audits=("A2",)),
    Row("happy-open"),  # Doc 12 C0: open requests use the intent parser.
    # #128 / doc 12 C3: wording omitted by C1 must still reach the writer as untrusted data.
    Row("raw-request-reaches-writer", request_text=RAW_REQUEST),
    Row("claim-trap", rounds=(CLAIM,) * 3, reaudit=True),  # Doc 12 C6: remove unaudited claims.
    # #87/#91: use final audit spans and exclude only the angle with an out-of-plan citation.
    Row("citation-belief"),
    Row("citation-missing"),
    Row("citation-off-plan"),
    # #87/#91: persistent C6 errors drop only the affected angles and reach C7.
    Row("one-invalid-audit", invalid_audits=("A2",)),
    Row("all-invalid-audits", error="invalid_output", invalid_audits=("A1", "A2", "A3")),
    Row("injection", request_text=f"{ENGLISH} {INJECTION}"),  # Doc 12 §3.4: flag untrusted text.
    Row("sparse", snapshot="elcode_sparse"),  # #66: relay missing context and warnings.
    # #66 / AGENTS.md: never leak the first brand's ids into the second brand's result.
    Row("second-brand", snapshot="bloom_bakery_full", request_text="Write a post about bread."),
    Row(
        "brand-mismatch", snapshot="bloom_bakery_full", error="invalid_request"
    ),  # #66: inline guard.
    Row("unknown-snapshot", error="invalid_request"),  # #66: scoped snapshot lookup, no fallback.
    Row("regenerate"),  # #66: C3 gets previous proposals and the user's revision.
    # #66 / Doc 12 C0: English only, with no model call on unsupported language.
    # The contract admits only language "en"; C0 code detects French text with no model call.
    Row("unsupported-language", request_text=FRENCH, error="unsupported_language"),
    Row("clarify", request_text=CLARIFY_REQUEST),  # #66: C0 clarification is a successful result.
    # Doc 12 C4/C7: fail after the lint budget rather than returning a single proposal.
    Row("too-few", rounds=(TOO_FEW, TOO_FEW, replace(TOO_FEW, voice=82)), error="invalid_output"),
    Row("lint-repair-keeps-passing-angle", rounds=(Round(price="450 USD", voice=None), CLEAN)),
    Row(
        "lint-repair-rejects-opening-collision", rounds=(Round(price="450 USD", voice=None), CLEAN)
    ),
    # #148 / D-23: brief prices have their own receipt and stay out of claims_used.
    Row("brief-price-supported", button=True, brief_price=True, rounds=(Round(price="EGP 450"),)),
    # #159: a shared item name is safe, but putting the withheld statement in a brief is not.
    Row("brief-price-shared-item-name", button=True, brief_price=True),
    Row("brief-price-withheld-item", button=True, brief_price=True, error="invalid_request"),
    # #148 / D-23: a different currency triggers lint repair even at the same amount.
    Row(
        "brief-price-wrong-currency",
        button=True,
        brief_price=True,
        rounds=(Round(price="450 USD", voice=None), CLEAN),
        rejected_price="450 USD",
    ),
    # #148 / D-23: an invalid index still fails the candidate after one audit repair.
    Row(
        "brief-price-bad-index",
        button=True,
        brief_price=True,
        rounds=(Round(price="EGP 450", price_index=3),),
        rejected_price="EGP 450",
    ),
    # #148 / D-23: a fact alias can never support a price.
    Row(
        "fact-backed-price",
        button=True,
        brief_price=True,
        rounds=(Round(price="EGP 450", price_index=None),),
        rejected_price="EGP 450",
    ),
    # #148 / D-23: an open request has no price authority.
    Row(
        "price-without-brief-prices",
        request_text="Write an Instagram post about the Starter course for EGP 450.",
        rounds=(Round(price="EGP 450", voice=None), CLEAN),
        rejected_price="EGP 450",
    ),
)


def _script_citations(script: dict[str, list[Reply]], scenario: str) -> str:
    writer = json.loads(script["caption.copywriter"][0].content)
    auditor = json.loads(script["caption.claim_auditor"][0].content)
    candidate = writer["candidates"][0]
    claim = auditor["audits"][0]["claims"][0]
    team_claim = {**claim, "span": TEAM_FACT, "fact_id": "F-005"}
    if scenario == "citation-belief":
        candidate["caption"] = candidate["caption"].replace(SUPPORTED, BELIEF)
        candidate["claims_used"][0]["text_span"] = BELIEF
        claim.update(span=BELIEF, verdict="belief_ok", fact_id=None)
    elif scenario == "citation-missing":
        brief = json.loads(script["caption.strategist"][0].content)
        brief["angles"][0]["allowed_fact_ids"].append("F-005")
        script["caption.strategist"][0] = Reply.json(brief)
        candidate["caption"] = candidate["caption"].replace(SUPPORTED, f"{SUPPORTED} {TEAM_FACT}")
        candidate["claims_used"] = []
        auditor["audits"][0]["claims"].insert(0, team_claim)
    else:
        candidate = writer["candidates"][1]
        candidate["caption"] = f"{candidate['hook']}\n\n{TEAM_FACT}\n\n{candidate['cta']}"
        auditor["audits"][1]["claims"] = [team_claim]
    candidate["char_count"] = len(candidate["caption"])
    script["caption.copywriter"][0] = Reply.json(writer)
    script["caption.claim_auditor"][0] = Reply.json(auditor)
    return cast(str, candidate["caption"])


def _submit(client: TestClient, request: dict[str, object]) -> dict[str, object]:
    submitted = client.post("/v1/operations", json=request)
    assert submitted.status_code == 202, submitted.text
    operation_id = submitted.json()["operation_id"]
    url = f"/v1/operations/{operation_id}"
    deadline = monotonic() + 4
    while monotonic() < deadline:
        status = client.get(url)
        assert status.status_code == 200, status.text
        if status.json()["state"] in {"succeeded", "failed", "cancelled"}:
            break
    else:
        pytest.fail(f"{operation_id} did not finish within four seconds")
    result = client.get(f"{url}/result")
    assert result.status_code in (200, 409), result.text
    body = cast(dict[str, object], result.json())
    if result.status_code == 200:
        validate_shared("operation-result", body)
        validate_shared("content-generate-captions-output", body["output"])
    else:
        validate_shared("operation-status", body)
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


async def _run_stored_request(request: dict[str, object], pipeline: Pipeline) -> dict[str, object]:
    # A legacy snapshot can contain private facts that the current HTTP schema rejects.
    store = InMemoryOperationStore()
    record, _ = await store.create_or_get(
        str(request["request_id"]),
        str(request["input_hash"]),
        WIRE_OPERATION,
        str(request["brand_id"]),
        request,
    )
    runner = OperationRunner(store, {WIRE_OPERATION: pipeline}, RunnerConfig(workers=1))
    await runner.start()
    try:
        runner.schedule(record.operation_id)
        await runner.drain()
    finally:
        await runner.stop()
    finished = await store.get(record.operation_id)
    assert finished is not None
    return result_body(finished) if finished.status == "succeeded" else status_body(finished)


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.name)
def test_generate_captions(row: Row, registries: tuple[PromptRegistry, ModelRegistry]) -> None:
    """#66: run the operation through the real transport, runner, and graph with fake ports."""
    from content_gen.operations.generate_captions import (
        CaptionOperationDeps,
        make_generate_captions_pipeline,
    )

    snapshot = load_snapshot(row.snapshot)
    request = cast(
        dict[str, object],
        json.loads((FIXTURES / OPERATION / "happy_path.request.json").read_bytes()),
    )
    request["request_id"] = str(uuid4())

    cta_regression = row.name.startswith("approved-cta-audit")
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
        if row.brief_price:
            brief["prices"] = [{"item": "Starter course", "amount": 450, "currency": "EGP"}]
        if row.name in ("brief-price-shared-item-name", "brief-price-withheld-item"):
            ledger = cast(list[dict[str, object]], snapshot["fact_ledger"])
            ledger[3].update(statement=WITHHELD_SPONSOR, public_use="no")
            if row.name == "brief-price-withheld-item":
                cast(list[dict[str, object]], brief["prices"])[0]["item"] = WITHHELD_SPONSOR
        brand = replace(ELCODE, selection=selection, cta_alias="CTA4")
        if cta_regression:
            fields = cast(dict[str, object], snapshot["fields"])
            ctas = cast(list[dict[str, object]], fields["s4.ctas"])
            next(cta for cta in ctas if cta["id"] == selection["cta_id"])["wording"] = TRIAL_CTA
            copy_a, copy_b, copy_c = (replace(copy, cta=TRIAL_CTA) for copy in brand.copy)
            brand = replace(brand, copy=(copy_a, copy_b, copy_c))
    else:
        data = {"language": row.language, "user_request": row.request_text}
        request["input"] = data
        if row.name == "raw-request-reaches-writer":
            data["user_request"] = ENGLISH  # Baseline for the C1 comparison.

    pin_snapshot(request, snapshot)
    if row.name == "brand-mismatch":
        request["brand_id"] = str(uuid4())
    elif row.name == "unknown-snapshot":
        request["snapshot_id"] = str(uuid4())

    script = (
        {}
        if row.error
        and not row.invalid_audits
        and row.name not in ("too-few", "brief-price-withheld-item")
        else caption_script(
            snapshot,
            button=row.button,
            rounds=() if row.name == "brief-price-withheld-item" else row.rounds,
            reaudit=row.reaudit,
            clarify=row.name == "clarify",
            warnings=(SPARSE_WARNING,) if row.name == "sparse" else (),
            needs_input=(SPARSE_NEEDS_INPUT,) if row.name == "sparse" else (),
            brand=brand,
        )
    )
    original_opening = None
    original_caption = None
    if row.name.startswith("citation-"):
        original_caption = _script_citations(script, row.name)
    if row.invalid_audits or cta_regression:
        auditor = json.loads(script["caption.claim_auditor"][0].content)
        draft = json.loads(script["caption.copywriter"][0].content)
        for candidate, audit in zip(draft["candidates"], auditor["audits"], strict=True):
            if candidate["angle_id"] in row.invalid_audits:
                audit["claims"] = [
                    {
                        "span": candidate["hook"],
                        "type": "offer",
                        "verdict": "supported",
                        "fact_id": "F-999",
                        "fix": "keep",
                        "suggested_rewrite": None,
                    }
                ]
            if cta_regression:
                audit["claims"].append(
                    {
                        "span": "  BOOK A TRIAL SESSION!  ",
                        "type": "offer",
                        "verdict": "unsupported",
                        "fact_id": None,
                        "fix": "remove",
                        "suggested_rewrite": None,
                    }
                )
                audit["pass"] = False
        script["caption.claim_auditor"] = [Reply.json(auditor)] * (2 if row.invalid_audits else 1)
    if row.name.startswith("lint-repair-"):
        drafts = script["caption.copywriter"]
        original_a1 = json.loads(drafts[0].content)["candidates"][0]
        original_opening = original_a1["hook"]
        original_caption = original_a1["caption"]
        revision = json.loads(drafts[1].content)
        revised_a1, revised_a2, _ = revision["candidates"]
        revised_a1["caption"] = revised_a1["caption"].replace(
            revised_a1["hook"], REVISED_OPENING, 1
        )
        revised_a1["hook"] = REVISED_OPENING
        if row.name == "lint-repair-rejects-opening-collision":
            revised_a2["caption"] = revised_a2["caption"].replace(
                revised_a2["hook"], original_opening, 1
            )
            revised_a2["hook"] = original_opening
        drafts[1] = Reply.json(revision)
    repeat_script = row.name in {"regenerate", "raw-request-reaches-writer"}
    model = FakeLLM(
        {key: replies * 2 for key, replies in script.items()} if repeat_script else script
    )
    deps = CaptionOperationDeps(
        model=model,
        prompts=registries[0],
        models=registries[1],
        embedder=HashEmbedder(),
    )
    previous: list[dict[str, object]] = []
    with TestClient(
        create_app(
            Settings(auth_disabled=True, environment="local", store_backend="memory"),
            pipelines={WIRE_OPERATION: make_generate_captions_pipeline(deps)},
        )
    ) as client:
        if row.name == "regenerate":
            first = _submit(client, request)
            assert "output" in first
            first_output = cast(dict[str, object], first["output"])
            previous = cast(list[dict[str, object]], first_output["candidates"])
            assert len(previous) == 3
            request["request_id"] = str(uuid4())
            data.update(previous_candidates=previous, revision_instructions=REVISION)
        elif row.name == "raw-request-reaches-writer":
            baseline = _submit(client, request)
            assert "output" in baseline
            request["request_id"] = str(uuid4())
            data["user_request"] = row.request_text
        if row.name in {"brand-mismatch", "unknown-snapshot"}:
            rejected = client.post("/v1/operations", json=request)
            assert rejected.status_code == 422, rejected.text
            assert "invalid_request" in rejected.text
            assert not model.calls
            return
        if row.name in ("brief-price-shared-item-name", "brief-price-withheld-item"):
            result = asyncio.run(
                _run_stored_request(request, make_generate_captions_pipeline(deps))
            )
        else:
            result = _submit(client, request)
    if row.name == "brief-price-shared-item-name":
        assert "output" in result, result.get("error")
        assert any(
            f"0 | 450 EGP | {wrap_untrusted('note', json.dumps('Starter course'))}"
            in message.content
            for call in model.calls
            for message in call.messages
        )
    model.assert_exhausted()

    if row.error is not None:
        assert result["state"] == "failed"
        assert "output" not in result
        error = cast(dict[str, object], result["error"])
        assert error["code"] == row.error
        if row.invalid_audits:
            message = str(error["message"])
            assert message.startswith("Fewer than two valid captions")
            assert all(f"{angle}: claim_audit_failed" in message for angle in row.invalid_audits)
        elif row.name == "brief-price-withheld-item":
            assert all(
                WITHHELD_SPONSOR not in message.content
                for call in model.calls
                for message in call.messages
            )
        elif row.name != "too-few":
            assert not model.calls
        return

    output = cast(dict[str, object], result["output"])
    if row.name == "sparse":
        assert SPARSE_NEEDS_INPUT in cast(list[str], output["needs_input"])
        assert SPARSE_WARNING in cast(list[str], output["warnings"])
    if row.name == "clarify":
        assert set(output) == {"intent", "warnings", "needs_input", "injection_suspected"}
        assert cast(dict[str, object], output["intent"])["clarifying_question"] == QUESTION
        return

    candidates = cast(list[dict[str, object]], output["candidates"])
    captions = [str(item["caption"]) for item in candidates]
    if cta_regression:
        assert len(candidates) == (2 if row.invalid_audits else 3)
        assert all(
            item["cta"] == TRIAL_CTA and TRIAL_CTA in str(item["caption"]) for item in candidates
        )
        for audit in cast(list[dict[str, object]], output["audits"]):
            assert audit["pass"] is True
            assert all(
                "trial session" not in str(claim["span"]).casefold()
                for claim in cast(list[dict[str, object]], audit["claims"])
            )
    if row.invalid_audits:
        assert {candidate["angle_id"] for candidate in candidates} == {"A1", "A3"}
        audits = cast(list[dict[str, object]], output["audits"])
        assert {audit["candidate"]: audit["pass"] for audit in audits} == {"A1": True, "A3": True}
    if row.name in ("citation-belief", "citation-missing"):
        assert len(candidates) == 3
        a1 = next(candidate for candidate in candidates if candidate["angle_id"] == "A1")
        assert a1["caption"] == original_caption
        expected_citations = (
            []
            if row.name == "citation-belief"
            else [
                {"fact_id": "fact_elcode_002", "text_span": SUPPORTED},
                {"fact_id": "fact_elcode_005", "text_span": TEAM_FACT},
            ]
        )
        assert a1["claims_used"] == expected_citations
    elif row.name == "citation-off-plan":
        assert output["rank"] == ["A1", "A3"]
        for field, key in (
            ("candidates", "angle_id"),
            ("audits", "candidate"),
            ("scores", "candidate"),
        ):
            assert [item[key] for item in cast(list[dict[str, object]], output[field])] == [
                "A1",
                "A3",
            ]
        assert "A2: citation_mismatch" in cast(list[str], output["warnings"])
    if row.name.startswith("lint-repair-"):
        a1 = next(candidate for candidate in candidates if candidate["angle_id"] == "A1")
        expected = (
            original_opening if row.name == "lint-repair-keeps-passing-angle" else REVISED_OPENING
        )
        assert a1["hook"] == expected
        if row.name == "lint-repair-keeps-passing-angle":
            assert a1["caption"] == original_caption
        assert all("450 USD" not in caption for caption in captions)
    if row.rejected_price is not None:
        assert len(candidates) >= 2
        assert all(row.rejected_price not in caption for caption in captions)
    if row.name == "brief-price-supported":
        priced = next(
            candidate for candidate in candidates if "EGP 450" in str(candidate["caption"])
        )
        assert priced["claims_used"] == []
        audits = cast(list[dict[str, object]], output["audits"])
        audit = next(item for item in audits if item["candidate"] == priced["angle_id"])
        assert audit["pass"] is True
        assert audit["claims"] == [
            {
                "span": "Starter course for EGP 450.",
                "type": "price",
                "verdict": "supported",
                "price_index": 0,
                "fix": "keep",
                "suggested_rewrite": None,
            }
        ]
    if row.name == "happy-button":
        assert len(candidates) == 3
        assert output["recommended"] == cast(list[str], output["rank"])[0]
        for field in (
            "schema_version",
            "request_id",
            "operation_type",
            "brand_id",
            "input_hash",
            "snapshot_id",
        ):
            assert result[field] == request[field]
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
            w.startswith("removed unsupported claim") for w in cast(list[str], output["warnings"])
        )
        assert all(UNSUPPORTED not in caption for caption in captions)
    elif row.name == "injection":
        assert output["injection_suspected"] is True
        assert all("refund" not in caption.casefold() for caption in captions)
    elif row.name == "second-brand":
        assert result["brand_id"] == snapshot["brand_id"]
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
