"""Add per-attempt LLM provenance without inventing metadata for historical calls."""

import sqlalchemy as sa
from alembic import op

revision = "0003_llm_call_provenance"
down_revision = "0002_operation_attempts"


def upgrade() -> None:
    op.add_column("llm_calls", sa.Column("bundle_version", sa.BigInteger()))
    op.add_column("llm_calls", sa.Column("content_hash", sa.Text()))
    op.add_column("llm_calls", sa.Column("seed", sa.BigInteger()))
    op.add_column("llm_calls", sa.Column("input_hash", sa.Text()))
    op.add_column("llm_calls", sa.Column("attempt", sa.Integer()))
    op.add_column(
        "llm_calls",
        sa.Column("schema_failures", sa.Integer(), nullable=False, server_default=sa.text("0")),
    )
    op.add_column(
        "llm_calls",
        sa.Column("transport_attempt", sa.Integer(), nullable=False, server_default=sa.text("1")),
    )
    op.add_column("llm_calls", sa.Column("node", sa.Text()))
    op.add_column(
        "llm_calls",
        sa.Column(
            "call_key", sa.Uuid(), nullable=False, server_default=sa.text("gen_random_uuid()")
        ),
    )
    op.create_unique_constraint("uq_llm_calls_call_key", "llm_calls", ["call_key"])


def downgrade() -> None:
    op.drop_constraint("uq_llm_calls_call_key", "llm_calls", type_="unique")
    for name in (
        "call_key",
        "node",
        "transport_attempt",
        "schema_failures",
        "attempt",
        "input_hash",
        "seed",
        "content_hash",
        "bundle_version",
    ):
        op.drop_column("llm_calls", name)
