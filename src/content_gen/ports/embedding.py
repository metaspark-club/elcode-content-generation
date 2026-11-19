"""Embedding boundary: implementations are supplied by adapters, not caption agents."""

from collections.abc import Sequence
from typing import Protocol


class EmbeddingPort(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Return one same-dimensional embedding per input, preserving input order."""
        ...
