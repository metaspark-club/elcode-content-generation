"""#87: pilot metrics include pending posts and report no private identifiers."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from content_gen.evals.pilot import PilotPost, main, summarize_pilot


def test_pilot_metrics_at_cutoff(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def post(post_id: str, submitted: str, approved: str | None, *revisions: str) -> str:
        return json.dumps(
            {
                "post_id": post_id,
                "submitted_at": submitted,
                "approved_at": approved,
                "revision_requested_at": revisions,
            }
        )

    start = "2026-12-01T09:00:00+02:00"
    cutoff = "2026-12-01T11:00:00+02:00"
    path = tmp_path / "events.jsonl"
    path.write_text(
        "\n".join(
            (
                post("private-id-1", start, "2026-12-01T10:00:00+02:00", start, cutoff),
                post("private-id-2", start, "2026-12-01T12:00:00+02:00", cutoff),
                post("private-id-3", "2026-12-01T13:00:00+02:00", None),
            )
        ),
        encoding="utf-8",
    )
    assert main([str(path), "--cutoff", cutoff]) == 0
    output = capsys.readouterr().out
    assert "private-id" not in output
    report = json.loads(output)
    assert report == {
        "cutoff": "2026-12-01T09:00:00+00:00",
        "posts": 2,
        "approved": 1,
        "pending_at_cutoff": 1,
        "submitted_after_cutoff": 1,
        "approval_rate": 0.5,
        "time_to_approval_seconds": {"n": 1, "mean": 3600.0, "median": 3600.0},
        "revision_rounds": {"n": 2, "mean": 1.0, "median": 1.0},
        "revision_rounds_for_approved": {"n": 1, "mean": 1.0, "median": 1.0},
    }


def test_pilot_metrics_reject_duplicate_posts() -> None:
    cutoff = datetime(2026, 12, 1, tzinfo=UTC)
    post = PilotPost(post_id="same-post", submitted_at=cutoff)
    with pytest.raises(ValueError, match="Duplicate or blank post ID in pilot row 2"):
        summarize_pilot([post, post], cutoff)
