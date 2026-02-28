"""Configuration utilities for the quant research assistant."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    """Configuration for market data retrieval."""

    tickers: list[str] = Field(default_factory=lambda: ["SPY", "QQQ", "TLT"])
    lookback_period: str = "1y"
    interval: str = "1d"
    cache_dir: Path = Path("app/data/cache")


class NewsConfig(BaseModel):
    """Configuration for macro news retrieval."""

    relevance_keywords: list[str] = Field(
        default_factory=lambda: [
            "inflation",
            "rates",
            "federal reserve",
            "gdp",
            "jobs",
            "yield",
            "recession",
            "oil",
            "currency",
            "treasury",
        ]
    )
    max_items: int = 12


class RiskConfig(BaseModel):
    """Configuration for backtest risk parameters."""

    position_size: float = 1.0
    transaction_cost: float = 0.0005
    slippage: float = 0.0002


class AppConfig(BaseModel):
    """Root application config."""

    data: DataConfig = Field(default_factory=DataConfig)
    news: NewsConfig = Field(default_factory=NewsConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    report_dir: Path = Path("reports")


def load_config(config_path: str | Path = "configs/config.yaml") -> AppConfig:
    """Load env vars and YAML configuration into a typed object."""

    load_dotenv()
    path = Path(config_path)
    if not path.exists():
        return AppConfig()

    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig(**raw)
