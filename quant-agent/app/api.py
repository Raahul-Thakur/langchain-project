"""FastAPI layer for triggering the quant research workflow."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from app.agents.llm import LLMClient
from app.agents.research_agent import AutonomousQuantResearchAgent
from app.backtesting.vectorized_backtester import VectorizedBacktester
from app.config import load_config
from app.memory.hypothesis_memory import HypothesisMemory
from app.pipelines.daily_research import DailyResearchPipeline
from app.tools.hypothesis_generator import TradeHypothesisGenerator
from app.tools.macro_news import MacroNewsSummarizerTool
from app.tools.market_data import MarketDataTool

app = FastAPI(title="Autonomous Quant Research Assistant", version="1.0.0")


def build_agent() -> tuple[AutonomousQuantResearchAgent, DailyResearchPipeline]:
    """Build dependency graph for API usage."""

    config = load_config()
    llm = LLMClient()

    agent = AutonomousQuantResearchAgent(
        config=config,
        market_data_tool=MarketDataTool(Path(config.data.cache_dir)),
        macro_news_tool=MacroNewsSummarizerTool(llm, config.news.relevance_keywords, config.news.max_items),
        hypothesis_generator=TradeHypothesisGenerator(llm),
        backtester=VectorizedBacktester(),
        memory=HypothesisMemory(),
    )
    pipeline = DailyResearchPipeline(llm, Path(config.report_dir))
    return agent, pipeline


@app.get("/health")
def health() -> dict[str, str]:
    """Health endpoint for service monitoring."""

    return {"status": "ok"}


@app.post("/run")
def run_cycle() -> dict[str, str | dict]:
    """Execute full daily cycle and persist markdown report."""

    agent, pipeline = build_agent()
    payload, metrics = agent.run_daily_cycle()
    report_path = pipeline.generate_report(payload, metrics)
    return {
        "report_path": str(report_path),
        "metrics": metrics.model_dump(),
    }
