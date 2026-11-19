"""PostgreSQL sink for per-attempt model call metadata."""

import asyncio
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import Engine
from sqlalchemy.dialects.postgresql import insert

from content_gen.operations.provenance import LlmCallRecord
from content_gen.persistence.tables import llm_calls


class PostgresProvenanceSink:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    async def write(self, operation_id: str, records: Sequence[LlmCallRecord]) -> None:
        if records:
            await asyncio.to_thread(self._write, UUID(operation_id), records)

    def _write(self, operation_id: UUID, records: Sequence[LlmCallRecord]) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                insert(llm_calls).on_conflict_do_nothing(index_elements=[llm_calls.c.call_key]),
                [
                    {"operation_id": operation_id, "created_at": row.created_at, **row.metadata()}
                    for row in records
                ],
            )
