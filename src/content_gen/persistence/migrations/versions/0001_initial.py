"""Create operations, results, and provenance tables."""

from alembic import op

from content_gen.persistence.tables import image_jobs, llm_calls, operation_results, operations

revision = "0001_initial"
down_revision = None

# These definitions describe revision 0001. Freeze them here before a later
# revision changes any of these tables in the runtime metadata.
TABLES = (operations, operation_results, llm_calls, image_jobs)


def upgrade() -> None:
    conn = op.get_bind()
    for table in TABLES:
        table.create(conn)


def downgrade() -> None:
    conn = op.get_bind()
    for table in reversed(TABLES):
        table.drop(conn)
