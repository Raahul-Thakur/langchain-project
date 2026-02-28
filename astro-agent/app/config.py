"""Application configuration models and loaders."""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class LLMConfig(BaseModel):
    """OpenAI-compatible LLM endpoint configuration."""

    api_base: str = Field(default=os.getenv("LLM_API_BASE", "https://api.openai.com/v1"))
    api_key: str = Field(default=os.getenv("LLM_API_KEY", ""))
    model: str = Field(default=os.getenv("LLM_MODEL", "gpt-4o-mini"))
    timeout_seconds: float = Field(default=float(os.getenv("LLM_TIMEOUT_SECONDS", "60")))
    temperature: float = Field(default=float(os.getenv("LLM_TEMPERATURE", "0.2")))


class AppConfig(BaseModel):
    """Top-level application config."""

    reports_dir: str = Field(default=os.getenv("REPORTS_DIR", "reports"))
    user_simulations_dir: str = Field(default=os.getenv("USER_SIMULATIONS_DIR", "user_simulations"))
    log_level: str = Field(default=os.getenv("LOG_LEVEL", "INFO"))
    llm: LLMConfig = Field(default_factory=LLMConfig)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Get a cached app config instance."""

    return AppConfig()

