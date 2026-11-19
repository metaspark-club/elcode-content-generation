"""Dependencies shared by operations and pipelines."""

from dataclasses import dataclass

from .context import ContextPort
from .design_schema import DesignSchemaPort
from .image import ImagePort
from .model import ModelPort, VisionModelPort
from .registry import ModelRegistry
from .retrieval import RetrievalPort


@dataclass(frozen=True, slots=True)
class Ports:
    text_model: ModelPort
    vision_model: VisionModelPort
    image: ImagePort
    retrieval: RetrievalPort
    context: ContextPort
    design_schema: DesignSchemaPort
    models: ModelRegistry
