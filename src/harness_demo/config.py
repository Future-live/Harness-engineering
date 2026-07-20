"""Validated process configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_policy_path() -> Path:
    packaged_policy = Path(__file__).with_name("default_policy.json")
    return packaged_policy if packaged_policy.is_file() else Path("config/policy.json")


class Settings(BaseSettings):
    """Application settings loaded from environment variables and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="HARNESS_",
        extra="ignore",
        case_sensitive=False,
    )

    provider: Literal["openai", "mock"] = "openai"
    labeler_model_names: tuple[str, str, str, str] = (
        "gpt-4.1-mini",
        "gpt-4.1-mini",
        "gpt-4.1-mini",
        "gpt-4.1-mini",
    )
    judge_model_name: str = "gpt-4.1-mini"
    model_api_key: SecretStr | None = None
    model_base_url: str | None = None
    structured_output_method: Literal["json_schema", "function_calling", "json_mode"] = (
        "json_schema"
    )

    database_url: str = "sqlite:///./data/checkpoints.sqlite"
    checkpoint_aes_key: SecretStr | None = None
    policy_path: Path = Field(default_factory=default_policy_path)
    output_dir: Path = Path("outputs")

    model_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    node_timeout_seconds: float = Field(default=45.0, gt=0, le=600)
    model_max_attempts: int = Field(default=3, ge=1, le=10)
    retry_initial_interval_seconds: float = Field(default=0.5, ge=0, le=30)
    max_revision_rounds: int = Field(default=1, ge=0, le=3)
    max_concurrency: int = Field(default=8, ge=1, le=128)
    max_batch_size: int = Field(default=100, ge=1, le=10_000)
    max_text_chars: int = Field(default=10_000, ge=1, le=1_000_000)
    max_input_bytes: int = Field(default=5 * 1024 * 1024, ge=1024, le=1024**3)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("labeler_model_names")
    @classmethod
    def four_nonempty_labeler_models(
        cls, value: tuple[str, str, str, str]
    ) -> tuple[str, str, str, str]:
        if len(value) != 4 or any(not model.strip() for model in value):
            raise ValueError("exactly four non-empty labeler model names are required")
        return value

    @field_validator("judge_model_name")
    @classmethod
    def nonempty_judge_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("judge_model_name must not be blank")
        return value

    @field_validator("model_base_url")
    @classmethod
    def empty_url_is_none(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return value.rstrip("/")

    @field_validator("checkpoint_aes_key")
    @classmethod
    def valid_checkpoint_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None or not value.get_secret_value():
            return None
        key_length = len(value.get_secret_value().encode("utf-8"))
        if key_length not in (16, 24, 32):
            raise ValueError("checkpoint AES key must be 16, 24, or 32 UTF-8 bytes")
        return value

    @field_validator("database_url")
    @classmethod
    def supported_database(cls, value: str) -> str:
        if not value.startswith(("sqlite:///", "postgresql://", "postgres://")):
            raise ValueError("database_url must use sqlite:///, postgresql://, or postgres://")
        return value

    def require_model_credentials(self) -> None:
        if self.provider == "openai" and self.model_api_key is None:
            raise ValueError("HARNESS_MODEL_API_KEY is required when HARNESS_PROVIDER=openai")
