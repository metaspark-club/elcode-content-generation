"""Deterministic fake adapters for offline pipeline tests."""

from content_gen.adapters.fakes.context import FixtureContextPort
from content_gen.adapters.fakes.embedding import HashEmbedder
from content_gen.adapters.fakes.font_metrics import ApproxFontMetrics
from content_gen.adapters.fakes.llm import (
    FakeLLM,
    FakeScriptError,
    FakeVisionLLM,
    RecordedCall,
    Reply,
)
from content_gen.adapters.fakes.ocr import FakeOcr

__all__ = [
    "ApproxFontMetrics",
    "FakeLLM",
    "FakeOcr",
    "FakeScriptError",
    "FakeVisionLLM",
    "FixtureContextPort",
    "HashEmbedder",
    "RecordedCall",
    "Reply",
]
