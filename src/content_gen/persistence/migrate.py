"""Programmatic migration entry point."""

from alembic import command
from alembic.config import Config


def upgrade_database(url: str) -> None:
    """Upgrade the service schema to the packaged Alembic head."""
    config = Config()
    config.set_main_option("script_location", "content_gen.persistence:migrations")
    # Attributes keep the URL out of the ini parser (passwords can contain percent escapes).
    config.attributes["database_url"] = url
    command.upgrade(config, "head")
