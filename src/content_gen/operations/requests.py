"""Check constraints spanning the shared envelope and operation input."""

from elcode_contracts import OperationRequest

from content_gen.agents.v2_checks import selected_photos_in_scope
from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import parse_request
from content_gen.operations.snapshot import load_pinned_snapshot
from content_gen.pipelines.visuals.design import validate_design
from content_gen.prompts.blocks.core import strings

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
    revisions: dict[tuple[str, str], int] = {}
    for pin in request.depends_on:
        key = (pin.record_type, pin.record_id.root)
        if revisions.setdefault(key, pin.revision) != pin.revision:
            raise ContractViolation(
                "operation-request",
                [("$.depends_on", "A record cannot be pinned to conflicting revisions")],
            )
    pins = {kind for kind, _ in revisions}
    required = _REQUIRED_PINS[operation].copy()
    if operation == "content.clarify":
        if not request.input["context"]:
            raise ContractViolation(
                "content-clarify-input",
                [("$.input.context", "Provide a request, comment, or design summary")],
            )
        return request
    snapshot = load_pinned_snapshot(request.model_dump())
    if any(
        revision != snapshot["package_version"]
        for (kind, _), revision in revisions.items()
        if kind == "package_version"
    ):
        raise ContractViolation(
            "operation-request",
            [("$.depends_on", "Package pin must match the embedded package version")],
        )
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
    if operation == "content.generate_visual_draft" and not selected_photos_in_scope(
        snapshot, strings(request.input["selected_asset_ids"])
    ):
        raise ContractViolation(
            "content-generate-visual-draft-input",
            [("$.selected_asset_ids", "Selected assets must be photo candidates in the snapshot")],
        )
    return request
