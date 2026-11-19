"""Persist the operation restart attempt budget."""

import sqlalchemy as sa
from alembic import op

revision = "0002_operation_attempts"
down_revision = "0001_initial"


def upgrade() -> None:
    op.add_column(
        "operations",
        sa.Column("attempts", sa.Integer(), nullable=False, server_default=sa.text("0")),
    )


def downgrade() -> None:
    op.drop_column("operations", "attempts")
