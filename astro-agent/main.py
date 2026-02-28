"""CLI entrypoint for Astrophysics Simulation Explainer Agent."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import uvicorn

from app.config import get_config
from app.logging_config import configure_logging
from app.pipelines.orchestration import AstroAgentOrchestrator

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Astrophysics Simulation Explainer Agent")
    parser.add_argument("--api", action="store_true", help="Run FastAPI server.")
    parser.add_argument("--simulation", type=str, default="two_body", help="Simulation name.")
    parser.add_argument("--params", type=str, default="", help="Path to JSON file with parameters.")
    parser.add_argument("--verbosity", type=str, default="intermediate", choices=["beginner", "intermediate", "expert"])
    parser.add_argument("--question", type=str, default="", help="Optional question after run.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = get_config()
    configure_logging(config.log_level)

    if args.api:
        uvicorn.run("app.api:app", host=args.host, port=args.port, reload=False)
        return

    orchestrator = AstroAgentOrchestrator(config)
    params = {}
    if args.params:
        params = json.loads(Path(args.params).read_text(encoding="utf-8"))

    result = orchestrator.run_full_pipeline(args.simulation, params, args.verbosity)
    print(json.dumps(result.model_dump(mode="json"), indent=2))

    if args.question:
        answer = orchestrator.answer_question(args.question)
        print(json.dumps(answer.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()

