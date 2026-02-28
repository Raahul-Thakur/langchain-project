"""Application settings and logging configuration."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(slots=True)
class Settings:
    app_name: str = "Fraud Detection Triage Agent"
    environment: str = os.getenv("ENVIRONMENT", "dev")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    openai_api_base: str = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    db_url: str = os.getenv(
        "DB_URL",
        f"sqlite:///{(Path(__file__).resolve().parents[1] / 'data' / 'cases.db').as_posix()}",
    )
    high_risk_threshold: float = float(os.getenv("HIGH_RISK_THRESHOLD", "0.75"))
    review_threshold: float = float(os.getenv("REVIEW_THRESHOLD", "0.45"))


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


settings = Settings()
configure_logging(settings.log_level)
