"""Check constraints spanning the shared envelope and operation input."""

from elcode_contracts import OperationRequest

from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import parse_request
from content_gen.operations.snapshot import load_pinned_snapshot
from content_gen.pipelines.visuals.design import validate_design
from content_gen.pipelines.visuals.graph import draft_scope_violation
from content_gen.pipelines.visuals.state import VisualDraftRequest
from content_gen.pipelines.visuals.subject import draft_photo_sources
from content_gen.ports.object_store import is_object_key
from content_gen.prompts.blocks.core import mapping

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
    data = request.input
    revisions: dict[tuple[str, str], int] = {}
    for pin in request.depends_on:
        key = (pin.record_type, pin.record_id.root)
        if revisions.setdefault(key, pin.revision) != pin.revision:
            raise ContractViolation(
                "operation-request",
                [("$.depends_on", "A record cannot be pinned to conflicting revisions")],
            )
    if operation == "content.remove_background":
        if ("source_revision", str(data["source_revision_id"])) not in revisions:
            raise ContractViolation(
                "operation-request",
                [("$.depends_on", "Pin the source_revision matching input.source_revision_id")],
            )
        if not is_object_key(str(data["s3_key"])):
            raise ContractViolation(
                "content-remove-background-input", [("$.input.s3_key", "Invalid object key")]
            )
        return request
    if operation == "content.clarify":
        if not data["context"]:
            raise ContractViolation(
                "content-clarify-input",
                [("$.input.context", "Provide a request, comment, or design summary")],
            )
        return request
    pins = {kind for kind, _ in revisions}
    required = _REQUIRED_PINS[operation].copy()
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
        if data["target_kind"] == "layer":
            required.add("design_revision")
        elif "design_revision" in pins:
            raise ContractViolation(
                "operation-request",
                [("$.depends_on", "A caption target cannot pin design_revision")],
            )
        else:
            caption, current_text = str(data["caption"]), str(data["current_text"])
            start = caption.find(current_text)
            if start == -1 or start != caption.rfind(current_text):
                raise ContractViolation(
                    "content-rewrite-caption-field-input",
                    [
                        (
                            "$.input.current_text",
                            "The original field must occur exactly once in the caption",
                        )
                    ],
                )
    if operation == "content.interpret_feedback":
        if not str(data["comment"]).strip():
            raise ContractViolation(
                "content-interpret-feedback-input",
                [("$.input.comment", "Feedback requires a nonblank comment")],
            )
        if data["gate"] == "canvas":
            required.add("design_revision")
    if missing := required - pins:
        raise ContractViolation(
            "operation-request",
            [("$.depends_on", f"Missing revisions: {', '.join(sorted(missing))}")],
        )
    if operation == "content.regenerate_background":
        document = data["design_document"]
        validate_design(document)
        version = mapping(document)["version"]
        if any(
            revision != version
            for (kind, _), revision in revisions.items()
            if kind == "design_revision"
        ):
            raise ContractViolation(
                "operation-request",
                [("$.depends_on", "Design pin must match the embedded design version")],
            )
    if operation == "content.generate_visual_draft":
        if violation := draft_scope_violation(VisualDraftRequest.from_input(data), snapshot):
            raise ContractViolation("content-generate-visual-draft-input", [violation])
        draft_photo_sources(data.get("photo_sources"), snapshot, log_drops=True)
    return request
