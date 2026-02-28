from __future__ import annotations

import pandas as pd

from app.backtesting.vectorized_backtester import VectorizedBacktester


def test_vectorized_backtester_basic_correctness() -> None:
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    prices = pd.Series([100, 101, 102, 103, 104, 105], index=idx)
    signals = pd.Series([1, 1, 1, 1, 1, 1], index=idx)

    bt = VectorizedBacktester()
    report = bt.run(
        asset="SPY",
        prices=prices,
        signals=signals,
        position_size=1.0,
        transaction_cost=0.0,
        slippage=0.0,
    )

    assert report.cumulative_return > 0
    assert report.max_drawdown <= 0
    assert report.total_trades >= 1
