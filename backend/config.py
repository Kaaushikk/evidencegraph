"""Environment-backed application configuration."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="EG_", extra="ignore")

    postgres_dsn: SecretStr = SecretStr(
        "postgresql://evidencegraph:local_dev_only@127.0.0.1:5434/evidencegraph"
    )
    qdrant_url: str = "http://127.0.0.1:6335"
    health_timeout_seconds: float = Field(default=3.0, gt=0, le=30)
    corpus_dir: Path = Path("data/processed")
    retrieval_dir: Path = Path("data/retrieval")
    model_cache_dir: Path = Path("data/models")
