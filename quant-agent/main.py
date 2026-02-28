"""Entrypoint for autonomous quant research assistant."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from app.agents.llm import LLMClient
from app.agents.research_agent import AutonomousQuantResearchAgent
from app.backtesting.vectorized_backtester import VectorizedBacktester
from app.config import load_config
from app.memory.hypothesis_memory import HypothesisMemory
from app.pipelines.daily_research import DailyResearchPipeline
from app.tools.hypothesis_generator import TradeHypothesisGenerator
from app.tools.macro_news import MacroNewsSummarizerTool
from app.tools.market_data import MarketDataTool


def configure_logging() -> None:
    """Configure production-style logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def run_pipeline(config_path: str) -> Path:
    """Run daily research pipeline once and return report path."""

    config = load_config(config_path)
    llm = LLMClient()

    agent = AutonomousQuantResearchAgent(
        config=config,
        market_data_tool=MarketDataTool(Path(config.data.cache_dir)),
        macro_news_tool=MacroNewsSummarizerTool(llm, config.news.relevance_keywords, config.news.max_items),
        hypothesis_generator=TradeHypothesisGenerator(llm),
        backtester=VectorizedBacktester(),
        memory=HypothesisMemory(),
    )

    payload, metrics = agent.run_daily_cycle()
    pipeline = DailyResearchPipeline(llm_client=llm, report_dir=Path(config.report_dir))
    report_path = pipeline.generate_report(payload, metrics)

    logging.getLogger(__name__).info("Evaluation metrics: %s", metrics.model_dump())
    return report_path


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""

    parser = argparse.ArgumentParser(description="Autonomous Quant Research Assistant Agent")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config")
    parser.add_argument("--serve", action="store_true", help="Run FastAPI server")
    parser.add_argument("--host", default="127.0.0.1", help="FastAPI host")
    parser.add_argument("--port", default=8000, type=int, help="FastAPI port")
    return parser.parse_args()


def main() -> None:
    """Main runtime flow."""

    configure_logging()
    args = parse_args()

    if args.serve:
        uvicorn.run("app.api:app", host=args.host, port=args.port, reload=False)
        return

    report_path = run_pipeline(args.config)
    print(f"Report generated: {report_path}")


if __name__ == "__main__":
    main()
