"""Application configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os

from dotenv import load_dotenv


load_dotenv()


@dataclass(slots=True)
class AppConfig:
    """Runtime config loaded from environment variables."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    cache_dir: Path = field(default_factory=lambda: Path(os.getenv("F1_CACHE_DIR", ".fastf1_cache")))
    reports_dir: Path = field(default_factory=lambda: Path(os.getenv("F1_REPORTS_DIR", "reports")))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))
    llm_base_url: str | None = field(default_factory=lambda: os.getenv("LLM_BASE_URL"))
    llm_api_key: str | None = field(default_factory=lambda: os.getenv("LLM_API_KEY"))
    default_pit_loss_sec: float = field(default_factory=lambda: float(os.getenv("DEFAULT_PIT_LOSS_SEC", "21.5")))
    default_race_length: int = field(default_factory=lambda: int(os.getenv("DEFAULT_RACE_LENGTH", "57")))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

