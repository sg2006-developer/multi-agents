"""Runtime configuration, read from environment variables (and an optional .env file)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["auto", "openai", "offline"] = "auto"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o"
    openai_base_url: str | None = None
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    max_upload_mb: float = 10.0
    max_rows: int = 200_000
    report_cache_size: int = 32

    log_level: str = "INFO"
    log_json: bool = False

    @property
    def resolved_provider(self) -> Literal["openai", "offline"]:
        """`auto` picks OpenAI only when a key is present, so the app always runs."""
        if self.llm_provider == "auto":
            return "openai" if self.openai_api_key else "offline"
        return self.llm_provider


@lru_cache
def get_settings() -> Settings:
    return Settings()
