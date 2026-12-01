"""Offline #87 review accepts only the exact delivered image and matching label."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from content_gen.adapters.real.local_object_store import LocalObjectStore
from content_gen.evals.background_review import BackgroundExport
from content_gen.evals.cli import main
from content_gen.evals.scorers import CaseResult, final_generated_background
from content_gen.evals.sets import FIXTURES, JSON_OBJECT, ROOT, EvalCase


@pytest.mark.parametrize(
    ("scenario", "status"),
    [
        ("missing", 1),
        ("clean", 0),
        ("clean-shared-store", 0),
        ("baked-text", 1),
        ("tampered", 2),
        ("stale-label", 2),
        ("duplicate-label", 2),
    ],
)
def test_final_background_bundle(
    scenario: str, status: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review applies the release gate locally and detects changed bytes and labels."""
    case = EvalCase.model_validate(
        {
            "id": "poster",
            "operation_type": "content.generate_visual_draft",
            "request_fixture": "generate_visual_draft/happy_path",
            "expect": {"state": "succeeded"},
        }
    )
    fixture = FIXTURES / "generate_visual_draft" / "happy_path.result.json"
    result = CaseResult("succeeded", JSON_OBJECT.validate_json(fixture.read_bytes()), 0)
    final = final_generated_background(case, result)
    assert final is not None
    local = tmp_path / "live"
    shared = tmp_path / "worker-mount" if scenario == "clean-shared-store" else None
    data = b"unchanged final image bytes"
    asyncio.run(LocalObjectStore(shared or local / "objects").put(final.s3_key, data, "image/png"))
    directory = tmp_path / "review"
    bundle = BackgroundExport(directory, local, objects_dir=shared)
    bundle.capture(case.id, final)
    bundle.finish(set_name="visual", started_at=datetime(2026, 12, 1, tzinfo=UTC), cases=2)
    path = directory / f"{final.asset_id}.png"
    assert path.read_bytes() == data
    label_path = directory / "labels.json"
    labels = json.loads(label_path.read_bytes())
    assert labels[0]["asset_id"] == final.asset_id
    if scenario != "missing":
        labels[0]["baked_text"] = scenario == "baked-text"
    if scenario == "stale-label":
        labels[0]["sha256"] = "0" * 64
    if scenario == "duplicate-label":
        labels.append(labels[0])
    label_path.write_text(json.dumps(labels), encoding="utf-8")
    if scenario == "tampered":
        path.write_bytes(b"changed")
    assert main(["review-backgrounds", str(directory)]) == status
    output = capsys.readouterr()
    if status == 2:
        assert output.err.startswith("evals: ")
        return
    report = json.loads(output.out)
    gate = report["gates"]["v3_baked_text"]
    assert (report["cases"], report["eligible_final_backgrounds"]) == (2, 1)
    assert gate["threshold"] == 0.02
    if scenario == "missing":
        assert report["missing_labels"] == [final.asset_id]
        assert (gate["passed"], gate["n"]) == (None, 0)
    else:
        assert report["missing_labels"] == []
        assert (gate["passed"], gate["n"]) == (scenario.startswith("clean"), 1)


def test_fake_run_cannot_export_backgrounds(tmp_path: Path) -> None:
    """Generated fixtures from the stub cannot become final background evidence."""
    directory = tmp_path / "review"
    assert main(["run", "smoke", "--background-review-dir", str(directory)]) == 2
    assert not directory.exists()


def test_custom_background_export_requires_private_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#85 / #161: private image export destinations are checked before model setup."""
    args = [
        "run",
        str(tmp_path / "custom.jsonl"),
        "--backend",
        "live",
        "--approved-external-data",
        "--runs-dir",
        str(tmp_path / "results"),
        "--image-matrix",
        str(tmp_path / "unused.toml"),
        "--background-review-dir",
        str(ROOT / "docs" / "private-background-export"),
    ]
    assert main(args) == 2
    assert "under evals/private or outside Git" in capsys.readouterr().err
