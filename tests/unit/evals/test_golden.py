import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from content_gen.evals.compare import Budget
from content_gen.evals.copywriter import run_copywriter
from content_gen.evals.golden import main
from content_gen.evals.sets import EvalCase, load_set


@pytest.fixture
def mixed_golden(tmp_path: Path) -> Path:
    approved = next(
        case for case in load_set("multi_brand").cases if case.id == "brand-bloom-weekday-toast"
    )
    cases: tuple[EvalCase, ...] = (
        approved.model_copy(update={"tags": ["golden"]}),
        approved.model_copy(update={"id": "duplicated-brief", "tags": ["golden"]}),
        approved.model_copy(update={"id": "seeded-brief", "tags": ["synthetic", "seeded"]}),
    )
    path = tmp_path / "mixed.jsonl"
    path.write_text("\n".join(case.model_dump_json() for case in cases), encoding="utf-8")
    return path


def test_golden_inventory_reports_only_aggregate_counts(
    mixed_golden: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#85: separate seeded and duplicate rows from distinct usable golden briefs."""
    assert main([str(mixed_golden)]) == 0
    output = capsys.readouterr()
    summary = json.loads(output.out)
    assert summary["total_cases"] == 3
    assert summary["golden_tagged"] == 2
    assert summary["duplicate_golden_briefs"] == 1
    assert summary["seeded_or_synthetic"] == 1
    assert summary["eligible_golden_briefs"] == 1
    assert summary["additional_briefs_needed"] == 29
    assert summary["structurally_ready"] is False
    assert "brand-bloom-weekday-toast" not in output.out
    assert output.err == ""


def test_golden_inventory_redacts_invalid_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#85: invalid rows must not echo a private path or payload in diagnostics."""
    path = tmp_path / "unpublished.jsonl"
    path.write_text('{"request":"unpublished-brief"}', encoding="utf-8")
    assert main([str(path)]) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "unpublished" not in output.err


def test_copywriter_rejects_mixed_golden_and_seeded_selection(
    mixed_golden: Path, tmp_path: Path
) -> None:
    """#92: attestation does not let seeded rows contaminate a golden comparison."""
    with pytest.raises(
        ValueError, match="Select golden or seeded/synthetic copywriter cases separately"
    ):
        run_copywriter(
            str(mixed_golden),
            case_ids=[],
            model_names=["small"],
            matrix_path=tmp_path / "matrix-must-not-open.toml",
            env={},
            budget=Budget(max_requests=1, max_cost=1),
            cache_dir=None,
            approved_external_data=True,
            started_at=datetime.now(UTC),
            runs_dir=tmp_path / "reports",
        )
