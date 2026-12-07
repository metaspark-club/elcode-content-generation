"""Service settings, read from the environment (prefix ``CONTENT_GEN_``)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Defaults are for local development with docker compose."""

    model_config = SettingsConfigDict(env_prefix="CONTENT_GEN_", env_file=".env", extra="ignore")

    environment: str = "local"
    service_secret: SecretStr | None = None
    service_secret_previous: SecretStr | None = None
    auth_disabled: bool = False
    store_backend: Literal["memory", "postgres"] = "memory"
    runner_workers: int = 2
    # Hosted test models are slower than the 90 s production target.
    caption_timeout_s: float = Field(default=90.0, gt=0, allow_inf_nan=False)
    pipeline_backend: Literal["stub", "live"] = "stub"
    models_config: Path | None = None
    objects_backend: Literal["local", "s3"] = "local"
    objects_dir: Path = Path("var/objects")
    objects_bucket: str = ""
    objects_region: str = ""
    objects_endpoint: str | None = None
    image_config: Path | None = None
    image_worker_config: Path | None = None
    database_url: str = Field(
        default="postgresql+psycopg://content_gen:content_gen@localhost:5432/content_gen",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
