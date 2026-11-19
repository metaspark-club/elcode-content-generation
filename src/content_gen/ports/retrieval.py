"""Brand-scoped fallback when a snapshot lacks retrieval candidates (#24)."""

from collections.abc import Sequence
from typing import Literal, Protocol

from content_gen.contracts.generated.context_snapshot_schema import RetrievalCandidates


class RetrievalPort(Protocol):
    async def candidates(
        self,
        brand_id: str,
        query: str,
        kinds: Sequence[Literal["facts", "passages", "photos", "logos"]],
        limit: int = 20,
    ) -> RetrievalCandidates: ...
