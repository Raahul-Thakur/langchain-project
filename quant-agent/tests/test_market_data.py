from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from app.tools.market_data import MarketDataTool


def test_market_data_fetch_and_cache(tmp_path: Path, monkeypatch) -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    sample = pd.DataFrame(
        {
            "Open": [1, 2, 3, 4, 5],
            "High": [1, 2, 3, 4, 5],
            "Low": [1, 2, 3, 4, 5],
            "Close": [1, 2, 3, 4, 5],
            "Adj Close": [1, 2, 3, 4, 5],
            "Volume": [100, 100, 100, 100, 100],
        },
        index=dates,
    )

    def fake_download(*args, **kwargs):
        return sample

    monkeypatch.setattr(yf, "download", fake_download)
    tool = MarketDataTool(cache_dir=tmp_path)

    fetched = tool.fetch_ohlcv("SPY", period="1mo", interval="1d")
    assert not fetched.empty
    assert "close" in fetched.columns

    def failing_download(*args, **kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(yf, "download", failing_download)
    cached = tool.fetch_ohlcv("SPY", period="1mo", interval="1d")
    assert not cached.empty
    assert cached.shape[0] == sample.shape[0]
