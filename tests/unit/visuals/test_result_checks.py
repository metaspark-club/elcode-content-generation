"""MI-080: candidate IDs must refer to delivered assets and lead with the design background."""

import json
from pathlib import Path
from typing import cast

import pytest

from content_gen.contracts import ContractViolation
from content_gen.pipelines.visuals.result_checks import validate_visual_result
from content_gen.prompts.blocks.core import mapping, records

FIXTURES = Path(__file__).resolve().parents[3] / "contracts/fixtures/generate_visual_draft"


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing-receipt", "Every candidate must appear in generated assets"),
        ("different-background", "The first candidate must be the design background"),
    ],
)
def test_background_candidate_receipts(case: str, message: str) -> None:
    """MI-080: reject mismatched candidate lists before publishing an operation result."""
    request = json.loads((FIXTURES / "happy_path.request.json").read_bytes())
    result = json.loads((FIXTURES / "happy_path.result.json").read_bytes())
    data = mapping(request["input"])
    output = cast(dict[str, object], result["output"])
    candidates = cast(list[str], output["background_candidates"])
    if case == "missing-receipt":
        candidates.append("asset_gen_missing_receipt")
    else:
        candidates[0] = str(records(output["vision_scores"])[0]["asset_id"])

    with pytest.raises(ContractViolation) as failure:
        validate_visual_result(
            request["operation_type"],
            data,
            output,
            mapping(data["snapshot"]),
            result["operation_id"],
        )
    assert failure.value.errors == [("$.output.background_candidates", message)]
