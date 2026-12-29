"""Environment-backed application configuration."""

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr, field_validator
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
    ocr_reference_corpus_dir: Path | None = None
    ocr_reference_retrieval_dir: Path | None = None
    model_cache_dir: Path = Path("data/models")
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("EG_OPENAI_API_KEY", "OPENAI_API_KEY")
    )
    answer_model: str = "gpt-5.4-mini-2026-03-17"
    generation_provider: Literal["openai", "ollama"] = "openai"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:9b-q4_K_M"
    ollama_thinking: bool = False
    ollama_context_tokens: int = Field(default=16384, ge=4096, le=32768)
    answer_max_output_tokens: int = Field(default=2000, ge=128, le=4096)
    answer_context_max_chars: int = Field(default=18000, ge=2000, le=30000)
    ocr_context_weight: float = Field(default=1.0, gt=0, le=1)
    ocr_supplemental_context: bool = False
    generation_timeout_seconds: float = Field(default=60, gt=0, le=120)
    requests_per_minute: int = Field(default=120, ge=1, le=600)
    request_burst: int = Field(default=30, ge=1, le=120)

    @field_validator("ollama_url")
    @classmethod
    def local_ollama_only(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise ValueError("Ollama must use an HTTP loopback address without credentials")
        return value.rstrip("/")
