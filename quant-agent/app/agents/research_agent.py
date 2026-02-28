"""Autonomous research agent orchestration."""

from __future__ import annotations

import json
import logging
from datetime import date

from langchain_core.tools import StructuredTool

from app.backtesting.vectorized_backtester import VectorizedBacktester
from app.config import AppConfig
from app.eval.metrics import RuntimeTracker, hypothesis_validity_rate
from app.memory.hypothesis_memory import HypothesisMemory
from app.models import BacktestReport, EvaluationMetrics, MacroSummary, TradeHypothesis
from app.tools.hypothesis_generator import TradeHypothesisGenerator
from app.tools.macro_news import MacroNewsSummarizerTool
from app.tools.market_data import MarketDataTool

LOGGER = logging.getLogger(__name__)


class AutonomousQuantResearchAgent:
    """End-to-end agent for daily quantitative research tasks."""

    def __init__(
        self,
        config: AppConfig,
        market_data_tool: MarketDataTool,
        macro_news_tool: MacroNewsSummarizerTool,
        hypothesis_generator: TradeHypothesisGenerator,
        backtester: VectorizedBacktester,
        memory: HypothesisMemory,
    ) -> None:
        self.config = config
        self.market_data_tool = market_data_tool
        self.macro_news_tool = macro_news_tool
        self.hypothesis_generator = hypothesis_generator
        self.backtester = backtester
        self.memory = memory

        self.tools = [
            StructuredTool.from_function(
                func=self.market_data_tool.fetch_ohlcv,
                name="fetch_market_data",
                description="Fetch OHLCV market data for a ticker.",
            ),
            StructuredTool.from_function(
                func=lambda: self.macro_news_tool.summarize().model_dump_json(),
                name="summarize_macro_news",
                description="Summarize macro financial news.",
            ),
        ]

    def run_daily_cycle(self) -> tuple[dict[str, object], EvaluationMetrics]:
        """Execute full autonomous research cycle and return structured payload and metrics."""

        tracker = RuntimeTracker()

        with tracker.measure("market_data_ms"):
            price_data = self.market_data_tool.fetch_many(
                tickers=self.config.data.tickers,
                period=self.config.data.lookback_period,
                interval=self.config.data.interval,
            )

        with tracker.measure("macro_summary_ms"):
            macro_summary: MacroSummary = self.macro_news_tool.summarize()

        with tracker.measure("hypothesis_generation_ms"):
            hypotheses: list[TradeHypothesis] = self.hypothesis_generator.generate(price_data, macro_summary)

        reports: list[BacktestReport] = []
        with tracker.measure("backtesting_ms"):
            for hypothesis in hypotheses:
                frame = price_data.get(hypothesis.asset)
                if frame is None or frame.empty or "close" not in frame.columns:
                    LOGGER.warning("Skipping hypothesis %s due to missing price data", hypothesis.asset)
                    continue
                prices = frame["close"].astype(float)
                signals = self.backtester.generate_signals_from_hypothesis(prices, hypothesis.direction)
                report = self.backtester.run(
                    asset=hypothesis.asset,
                    prices=prices,
                    signals=signals,
                    position_size=self.config.risk.position_size,
                    transaction_cost=self.config.risk.transaction_cost,
                    slippage=self.config.risk.slippage,
                )
                reports.append(report)
                self.memory.append(hypothesis, report)

        payload = {
            "as_of": str(date.today()),
            "macro_summary": macro_summary.model_dump(),
            "hypotheses": [h.model_dump() for h in hypotheses],
            "backtest_results": [r.model_dump() for r in reports],
            "recent_memory": self.memory.recent(5),
        }

        metrics = EvaluationMetrics(
            hypothesis_validity_rate=hypothesis_validity_rate(hypotheses, expected=3),
            backtest_runtime_ms=tracker.marks.get("backtesting_ms", 0.0),
            report_generation_latency_ms=0.0,
        )

        LOGGER.info("Daily cycle completed with payload: %s", json.dumps(payload)[:500])
        return payload, metrics
