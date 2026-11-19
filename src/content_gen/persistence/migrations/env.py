"""Run Alembic with a supplied URL or the service's database settings."""

from alembic import context
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from content_gen.config import get_settings
from content_gen.persistence.tables import metadata


def run_migrations(url: str) -> None:
    if context.is_offline_mode():
        context.configure(url=url, target_metadata=metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return

    engine = create_engine(url, poolclass=NullPool, hide_parameters=True)
    try:
        with engine.connect() as conn:
            context.configure(connection=conn, target_metadata=metadata)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


run_migrations(context.config.attributes.get("database_url") or get_settings().database_url)
