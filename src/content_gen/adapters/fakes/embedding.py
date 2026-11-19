"""Offline, deterministic embedding adapter; not a semantic model."""

from collections.abc import Sequence

from content_gen.fixtures.candidates import hash_embed


class HashEmbedder:
    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return [hash_embed(text) for text in texts]
