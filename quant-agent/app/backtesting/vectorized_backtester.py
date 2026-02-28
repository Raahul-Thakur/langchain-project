"""Vectorized backtesting engine for directional strategies."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.models import BacktestReport


class VectorizedBacktester:
    """Run vectorized backtests on price data and trading signals."""

    def run(
        self,
        asset: str,
        prices: pd.Series,
        signals: pd.Series,
        position_size: float = 1.0,
        transaction_cost: float = 0.0005,
        slippage: float = 0.0002,
    ) -> BacktestReport:
        """Compute strategy performance using fully vectorized operations."""

        prices = prices.astype(float).dropna()
        signals = signals.reindex(prices.index).fillna(0.0).clip(-1, 1)

        returns = prices.pct_change().fillna(0.0)
        positions = signals.shift(1).fillna(0.0) * position_size
        turnover = positions.diff().abs().fillna(0.0)

        costs = turnover * (transaction_cost + slippage)
        strategy_returns = positions * returns - costs

        equity_curve = (1.0 + strategy_returns).cumprod()
        cumulative_return = float(equity_curve.iloc[-1] - 1.0)

        stdev = float(strategy_returns.std(ddof=0))
        sharpe = float(np.sqrt(252) * strategy_returns.mean() / stdev) if stdev > 0 else 0.0

        running_peak = equity_curve.cummax()
        drawdown = equity_curve / running_peak - 1.0
        max_drawdown = float(drawdown.min())

        trade_mask = turnover > 0
        trade_returns = strategy_returns[trade_mask]
        win_rate = float((trade_returns > 0).mean()) if not trade_returns.empty else 0.0

        annualized_vol = float(strategy_returns.std(ddof=0) * np.sqrt(252))

        return BacktestReport(
            asset=asset,
            cumulative_return=cumulative_return,
            sharpe_ratio=sharpe,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            total_trades=int(trade_mask.sum()),
            annualized_volatility=annualized_vol,
        )

    @staticmethod
    def generate_signals_from_hypothesis(
        prices: pd.Series,
        direction: str,
        window: int = 5,
    ) -> pd.Series:
        """Simple vectorized momentum signal aligned with hypothesis direction."""

        momentum = prices.pct_change(window)
        base_signal = (momentum > 0).astype(float)
        base_signal = base_signal.replace(0.0, -1.0)

        if direction == "long":
            return base_signal.clip(lower=0.0)
        return (-base_signal).clip(upper=0.0)
