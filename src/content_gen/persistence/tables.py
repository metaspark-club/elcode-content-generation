"""SQLAlchemy Core definitions for service-owned operation state and provenance."""

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID

metadata = MetaData()

operations = Table(
    "operations",
    metadata,
    Column("operation_id", UUID(as_uuid=True), primary_key=True),
    Column("request_id", Text, nullable=False, unique=True),
    Column("input_hash", Text, nullable=False),
    Column("operation_type", Text, nullable=False),
    Column("brand_id", Text, nullable=False),
    Column("request", JSONB, nullable=False),
    Column("status", Text, nullable=False, index=True),
    Column("stage", Text, nullable=False),
    Column("progress_done", Integer, nullable=False),
    Column("progress_total", Integer, nullable=False),
    Column("warnings", JSONB, nullable=False),
    Column("needs_input", JSONB, nullable=False),
    Column("cancel_requested", Boolean, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("started_at", DateTime(timezone=True)),
    Column("completed_at", DateTime(timezone=True)),
    Column("attempts", Integer, nullable=False, server_default=text("0")),
    CheckConstraint(
        "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
        name="ck_operations_status",
    ),
    CheckConstraint(
        "0 <= progress_done AND progress_done <= progress_total",
        name="ck_operations_progress",
    ),
)

operation_results = Table(
    "operation_results",
    metadata,
    Column(
        "operation_id",
        UUID(as_uuid=True),
        ForeignKey(operations.c.operation_id, ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("result", JSONB(none_as_null=True)),
    Column("error", JSONB(none_as_null=True)),
)

llm_calls = Table(
    "llm_calls",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column(
        "operation_id",
        UUID(as_uuid=True),
        ForeignKey(operations.c.operation_id, ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column("agent", Text, nullable=False),
    Column("prompt_ref", Text, nullable=False),
    Column("model_alias", Text, nullable=False),
    Column("model_name", Text, nullable=False),
    Column("params", JSONB, nullable=False),
    Column("input_tokens", Integer),
    Column("output_tokens", Integer),
    Column("latency_ms", Integer),
    Column("status", Text, nullable=False),
    Column("error_code", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("bundle_version", BigInteger),
    Column("content_hash", Text),
    Column("seed", BigInteger),
    Column("input_hash", Text),
    Column("attempt", Integer),
    Column("schema_failures", Integer, nullable=False, server_default=text("0")),
    Column("transport_attempt", Integer, nullable=False, server_default=text("1")),
    Column("node", Text),
    Column(
        "call_key", UUID(as_uuid=True), nullable=False, server_default=text("gen_random_uuid()")
    ),
    UniqueConstraint("call_key", name="uq_llm_calls_call_key"),
)

image_jobs = Table(
    "image_jobs",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column(
        "operation_id",
        UUID(as_uuid=True),
        ForeignKey(operations.c.operation_id, ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column("kind", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("params", JSONB, nullable=False),
    Column("result", JSONB(none_as_null=True)),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
