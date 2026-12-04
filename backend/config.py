"""Environment-backed application configuration."""

from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="EG_", extra="ignore", populate_by_name=True
    )

    postgres_dsn: SecretStr = SecretStr(
        "postgresql://evidencegraph:local_dev_only@127.0.0.1:5434/evidencegraph"
    )
    qdrant_url: str = "http://127.0.0.1:6335"
    health_timeout_seconds: float = Field(default=3.0, gt=0, le=30)
    corpus_dir: Path = Path("data/processed")
    retrieval_dir: Path = Path("data/retrieval")
    model_cache_dir: Path = Path("data/models")
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("EG_OPENAI_API_KEY", "OPENAI_API_KEY")
    )
    answer_model: str = "gpt-5.4-mini-2026-03-17"
    answer_max_output_tokens: int = Field(default=2000, ge=128, le=4096)
    answer_context_max_chars: int = Field(default=18000, ge=2000, le=30000)
    generation_timeout_seconds: float = Field(default=60, gt=0, le=120)
