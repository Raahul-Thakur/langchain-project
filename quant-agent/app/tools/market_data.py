"""Market data retrieval with local caching and error handling."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

LOGGER = logging.getLogger(__name__)


class MarketDataTool:
    """Fetch OHLCV market data using yfinance and local CSV cache."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, ticker: str, period: str, interval: str) -> Path:
        safe = ticker.replace("^", "IDX_").replace("=", "_")
        return self.cache_dir / f"{safe}_{period}_{interval}.csv"

    def fetch_ohlcv(self, ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
        """Return OHLCV dataframe for a ticker with cache fallback on API errors."""

        path = self._cache_path(ticker, period, interval)

        try:
            data = yf.download(
                tickers=ticker,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=False,
                threads=False,
            )

            if data.empty:
                raise ValueError("Received empty dataset from provider")

            data.columns = [str(col).lower() for col in data.columns]
            data.index.name = "date"
            data.to_csv(path)
            return data
        except Exception as exc:
            LOGGER.warning("Primary market data fetch failed for %s: %s", ticker, exc)
            if path.exists():
                LOGGER.info("Using cached data for %s from %s", ticker, path)
                cached = pd.read_csv(path, index_col="date", parse_dates=True)
                return cached
            LOGGER.error("No cache available for %s", ticker)
            return pd.DataFrame(columns=["open", "high", "low", "close", "adj close", "volume"])

    def fetch_many(self, tickers: list[str], period: str, interval: str) -> dict[str, pd.DataFrame]:
        """Batch fetch data for multiple tickers."""

        return {ticker: self.fetch_ohlcv(ticker, period=period, interval=interval) for ticker in tickers}
