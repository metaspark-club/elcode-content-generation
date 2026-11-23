"""Check constraints spanning the shared envelope and operation input."""

from elcode_contracts import OperationRequest

from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import parse_request
from content_gen.operations.snapshot import load_pinned_snapshot
from content_gen.pipelines.visuals.design import validate_design

_REQUIRED_PINS = {
    "content.generate_captions": {"package_version", "brief_revision"},
    "content.rewrite_caption_field": {"package_version", "caption_revision"},
    "content.clarify": set(),
    "content.generate_visual_draft": {"package_version", "brief_revision", "caption_revision"},
    "content.regenerate_background": {"package_version", "caption_revision", "design_revision"},
    "content.interpret_feedback": {"caption_revision"},
}


def parse_content_request(payload: object) -> OperationRequest:
    request = parse_request(payload)
    operation = request.operation_type
    pins = {pin.record_type for pin in request.depends_on}
    required = _REQUIRED_PINS[operation].copy()
    if operation == "content.clarify":
        if not request.input["context"]:
            raise ContractViolation(
                "content-clarify-input",
                [("$.input.context", "Provide a request, comment, or design summary")],
            )
        return request
    load_pinned_snapshot(request.model_dump())
    if operation == "content.rewrite_caption_field":
        if request.input["target_kind"] == "layer":
            required.add("design_revision")
        elif "design_revision" in pins:
            raise ContractViolation(
                "operation-request",
                [("$.depends_on", "A caption target cannot pin design_revision")],
            )
    if operation == "content.interpret_feedback" and request.input["gate"] == "canvas":
        required.add("design_revision")
    if missing := required - pins:
        raise ContractViolation(
            "operation-request",
            [("$.depends_on", f"Missing revisions: {', '.join(sorted(missing))}")],
        )
    if operation == "content.regenerate_background":
        validate_design(request.input["design_document"])
    return request
