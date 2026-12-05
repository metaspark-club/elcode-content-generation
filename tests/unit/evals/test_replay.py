"""Paired replay scenarios for #205."""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import JsonValue

from content_gen.adapters.fakes import FakeLLM, FakeVisionLLM, Reply
from content_gen.evals.cli import main
from content_gen.evals.runner import LiveConfig, run_paired
from content_gen.evals.sets import ROOT, EvalCase, EvalSet, load_set
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping
from tests.e2e.visual_scripts import (
    HEADLINE,
    LOGO,
    TEMPLATE,
    V0,
    V1,
    V2,
    V3,
    V4,
    assets_reply,
    direction_reply,
    passing_scores,
    poster_reply,
)

CAPTION_ID = "generate_captions_happy_path"
VISUAL_ID = "generate_visual_draft_happy_path"


def test_paired_fake_rejects_one_changed_snapshot() -> None:
    """#205: a contract-valid treatment variant can regress one of two healthy controls."""
    dataset = EvalSet(
        "smoke", [case for case in load_set("smoke").cases if case.id in {CAPTION_ID, VISUAL_ID}]
    )

    def treatment(case: EvalCase, snapshot: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if case.id == CAPTION_ID:
            fields = snapshot["fields"]
            assert isinstance(fields, dict)
            fields["s5.voice.summary"] = "Replay-only voice guidance."
        return snapshot

    original = dataset.request_fingerprint()
    result = run_paired(dataset, treatment)
    caption, visual = result.cases
    assert caption.id == CAPTION_ID
    assert (caption.control.status, caption.treatment.status) == ("succeeded", "failed")
    assert caption.control.voice_score is not None
    assert caption.regression_reasons == ("status",)
    assert visual.id == VISUAL_ID
    assert visual.control == visual.treatment
    assert visual.control.vision_pass is True
    assert result.control.statuses == {"succeeded": 2}
    assert result.treatment.statuses == {"failed": 1, "succeeded": 1}
    assert result.control_sha256 == dataset.request_fingerprint() == original
    assert result.treatment_sha256 != original
    assert (result.regressions, result.verdict, result.exit_code) == (1, "reject", 1)


def test_cli_replay_identical_and_invalid_rules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#205: identical arms write both reports and an invalid rule list exits 2."""
    rules = tmp_path / "rules.json"
    rules.write_text("[]", encoding="utf-8")
    args = [
        "replay",
        "smoke",
        "--case",
        CAPTION_ID,
        "--case",
        VISUAL_ID,
        "--rules",
        str(rules),
        "--runs-dir",
        str(tmp_path),
    ]
    assert main(args) == 0
    (report_path,) = tmp_path.glob("smoke/replay/*/report.json")
    report = json.loads(report_path.read_bytes())
    assert (report["regressions"], report["verdict"]) == (0, "accept")
    assert report["control_sha256"] == report["treatment_sha256"]
    assert all(case["control"] == case["treatment"] for case in report["cases"])
    markdown = report_path.with_name("report.md").read_text("utf-8")
    assert markdown == capsys.readouterr().out
    assert markdown.endswith("regressions: 0\n\nverdict: accept\n")

    rules.write_text('[{"rule_id":"rule_replay"}]', encoding="utf-8")
    assert main(args) == 2
    assert "shared snapshot contract" in capsys.readouterr().err
    assert list(tmp_path.glob("smoke/replay/*/report.json")) == [report_path]


def test_visual_replay_pins_generation_seeds(tmp_path: Path) -> None:
    """#205: separate visual operations produce the same seeds through the real graph."""
    case = next(case for case in load_set("smoke").cases if case.id == VISUAL_ID)
    snapshot = mapping(mapping(case.payload()["input"])["snapshot"])

    def reject_network(request: httpx.Request) -> httpx.Response:
        pytest.fail(f"Unexpected request to {request.url.path}")

    config = LiveConfig(
        ModelRegistry.from_toml(ROOT / "config" / "models.sovereign.toml"),
        {"SOVEREIGN_API_KEY": "offline-test-key"},
        tmp_path,
        transport=httpx.MockTransport(reject_network),
        wrap_model=lambda _: FakeLLM(
            {
                V0: [poster_reply(HEADLINE)] * 2,
                V1: [direction_reply(TEMPLATE, snapshot)] * 2,
                V2: [assets_reply(snapshot, LOGO, None)] * 2,
            }
        ),
        wrap_vision=lambda _: FakeVisionLLM(
            {
                V3: passing_scores() * 2,
                V4: [Reply.json({"alt_text": f'Folded paper modules with the text "{HEADLINE}"'})]
                * 2,
            }
        ),
    )
    (pair,) = run_paired(EvalSet("smoke", [case]), [], backend="live", live=config).cases
    assert pair.control.status == pair.treatment.status == "succeeded"
    assert pair.control.vision_pass is pair.treatment.vision_pass is True
    control_seeds = [score.seed for score in pair.control.vision_scores]
    assert None not in control_seeds
    assert len(set(control_seeds)) == 2
    assert control_seeds == [score.seed for score in pair.treatment.vision_scores]
