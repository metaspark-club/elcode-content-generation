"""Service settings, read from the environment (prefix ``CONTENT_GEN_``)."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Defaults are for local development with docker compose."""

    model_config = SettingsConfigDict(env_prefix="CONTENT_GEN_", env_file=".env", extra="ignore")

    environment: str = "local"
    database_url: str = Field(
        default="postgresql+psycopg://content_gen:content_gen@localhost:5432/content_gen",
    )
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
