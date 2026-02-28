"""CLI and optional API entrypoint for F1 Strategy Analysis Agent."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field
import uvicorn

from app.config import AppConfig
from app.logging_config import setup_logging
from app.pipelines.race_strategy_pipeline import RaceStrategyPipeline
from app.tools.llm_client import LLMConfig

LOGGER = logging.getLogger(__name__)

app = FastAPI(title="F1 Strategy Analysis Agent", version="1.0.0")
PIPELINE: RaceStrategyPipeline | None = None
LAST_CONTEXT = None


class AnalyzeRequest(BaseModel):
    year: int = Field(..., ge=2018, le=2100)
    gp_name: str
    start_position: int = Field(6, ge=1, le=20)
    start_compound: str = Field("MEDIUM")


class QuestionRequest(BaseModel):
    question: str


def build_pipeline(cfg: AppConfig) -> RaceStrategyPipeline:
    llm_cfg = LLMConfig(model=cfg.llm_model, api_key=cfg.llm_api_key, base_url=cfg.llm_base_url)
    return RaceStrategyPipeline(
        cache_dir=(cfg.project_root / cfg.cache_dir),
        reports_dir=(cfg.project_root / cfg.reports_dir),
        prompts_dir=(cfg.project_root / "app" / "prompts"),
        llm_cfg=llm_cfg,
    )


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    global LAST_CONTEXT
    if PIPELINE is None:
        raise RuntimeError("Pipeline not initialized")
    artifacts = PIPELINE.run(req.year, req.gp_name, req.start_position, req.start_compound)
    LAST_CONTEXT = artifacts
    best = artifacts.simulations_df.nsmallest(1, "total_time_sec").iloc[0].to_dict()
    return {
        "report_path": str(artifacts.report_path),
        "best_strategy": best,
        "simulated_count": len(artifacts.simulations_df),
    }


@app.post("/ask")
def ask(req: QuestionRequest) -> dict:
    if LAST_CONTEXT is None:
        return {"error": "Run /analyze first to build race context."}
    return LAST_CONTEXT.qa_agent.answer(req.question, LAST_CONTEXT.qa_context)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="F1 Strategy Analysis Agent")
    parser.add_argument("--year", type=int, help="Race year")
    parser.add_argument("--gp", type=str, help="Grand Prix name, e.g. Bahrain")
    parser.add_argument("--start-position", type=int, default=6)
    parser.add_argument("--start-compound", type=str, default="MEDIUM")
    parser.add_argument("--question", type=str, default="")
    parser.add_argument("--api", action="store_true", help="Run FastAPI server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AppConfig()
    setup_logging(cfg.log_level)
    global PIPELINE
    PIPELINE = build_pipeline(cfg)

    if args.api:
        uvicorn.run("main:app", host=args.host, port=args.port, reload=False)
        return

    if not args.year or not args.gp:
        raise SystemExit("For CLI mode, provide --year and --gp, or run with --api")
    artifacts = PIPELINE.run(args.year, args.gp, args.start_position, args.start_compound)
    LOGGER.info("Report generated at %s", artifacts.report_path)
    if args.question:
        answer = artifacts.qa_agent.answer(args.question, artifacts.qa_context)
        LOGGER.info("Q&A answer: %s", answer["answer"])


if __name__ == "__main__":
    main()

