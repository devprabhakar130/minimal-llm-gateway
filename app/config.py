from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["groq", "openai", "gemini", "openrouter", "ollama", "mock"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    admin_api_key: str = "dev-admin-key-change-me"
    database_path: str = "./data/gateway.db"

    usd_to_inr_rate: float = 85.0
    default_reservation_max_tokens: int = 512

    primary_provider: ProviderName = "groq"
    primary_model: str = "llama-3.1-8b-instant"
    fallback_provider: ProviderName | None = "mock"
    fallback_model: str = "mock-fallback-v1"

    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    ollama_base_url: str = "http://localhost:11434/v1"

    provider_timeout_seconds: float = 15.0
    primary_max_retries: int = 1
    retry_backoff_seconds: float = 0.5
    cb_failure_threshold: int = 3
    cb_cooldown_seconds: float = 30.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
