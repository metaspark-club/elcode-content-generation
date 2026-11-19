"""Vendored contract models. Regenerate with bash scripts/generate_models.sh.

Use `parse()` at every boundary; never `Model.model_validate` raw input — generated
models do not enforce conditional schema rules (see contracts/README.md Runtime checks).
Only the 14 exported models are supported entry points; generated fragment classes
(`*3` etc.) are internal.
"""

from .boundary import ContractViolation as ContractViolation
from .boundary import parse as parse
from .boundary import validate_payload as validate_payload
from .generated.context_snapshot_schema import StructuredContentContextSnapshot as ContextSnapshot
from .generated.design_document_schema import DesignDocument as DesignDocument
from .generated.operations.clarify_request_schema import ClarifyRequest as ClarifyRequest
from .generated.operations.clarify_result_schema import ClarifyResult as ClarifyResult
from .generated.operations.generate_captions_request_schema import (
    GenerateCaptionsRequest as GenerateCaptionsRequest,
)
from .generated.operations.generate_captions_result_schema import (
    GenerateCaptionsResult as GenerateCaptionsResult,
)
from .generated.operations.generate_visual_draft_request_schema import (
    GenerateVisualDraftRequest as GenerateVisualDraftRequest,
)
from .generated.operations.generate_visual_draft_result_schema import (
    GenerateVisualDraftResult as GenerateVisualDraftResult,
)
from .generated.operations.interpret_feedback_request_schema import (
    InterpretFeedbackRequest as InterpretFeedbackRequest,
)
from .generated.operations.interpret_feedback_result_schema import (
    InterpretFeedbackResult as InterpretFeedbackResult,
)
from .generated.operations.regenerate_background_request_schema import (
    RegenerateBackgroundRequest as RegenerateBackgroundRequest,
)
from .generated.operations.regenerate_background_result_schema import (
    RegenerateBackgroundResult as RegenerateBackgroundResult,
)
from .generated.operations.rewrite_caption_field_request_schema import (
    RewriteCaptionFieldRequest as RewriteCaptionFieldRequest,
)
from .generated.operations.rewrite_caption_field_result_schema import (
    RewriteCaptionFieldResult as RewriteCaptionFieldResult,
)

__all__ = [
    "ClarifyRequest",
    "ClarifyResult",
    "ContextSnapshot",
    "ContractViolation",
    "DesignDocument",
    "GenerateCaptionsRequest",
    "GenerateCaptionsResult",
    "GenerateVisualDraftRequest",
    "GenerateVisualDraftResult",
    "InterpretFeedbackRequest",
    "InterpretFeedbackResult",
    "RegenerateBackgroundRequest",
    "RegenerateBackgroundResult",
    "RewriteCaptionFieldRequest",
    "RewriteCaptionFieldResult",
    "parse",
    "validate_payload",
]
