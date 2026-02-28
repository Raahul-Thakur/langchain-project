"""LangChain-style orchestration for simulation -> analysis -> explain -> QA."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agents.explanation_agent import ExplanationAgent
from app.agents.llm_client import OpenAICompatibleLLM
from app.agents.qa_agent import PhysicsQAAgent
from app.analysis.metrics import SimulationAnalyzer
from app.config import AppConfig
from app.pipelines.report_generator import ReportGenerator
from app.schemas import PipelineResult, QAResult
from app.simulations.registry import SimulationRegistry
from app.tools.evaluation import MetricsTracker
from app.tools.simulation_runner import SimulationRunner
from app.visualization.plotter import SimulationPlotter

logger = logging.getLogger(__name__)


class AstroAgentOrchestrator:
    """Autonomous workflow coordinating tools and agents."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.registry = SimulationRegistry()
        loaded_user = self.registry.load_user_simulations(config.user_simulations_dir)
        if loaded_user:
            logger.info("Loaded user simulations: %s", loaded_user)

        self.runner = SimulationRunner(self.registry)
        self.analyzer = SimulationAnalyzer()
        self.plotter = SimulationPlotter(Path(config.reports_dir) / "figures")
        self.reporter = ReportGenerator(config.reports_dir)
        self.metrics = MetricsTracker(Path(config.reports_dir) / "metrics.jsonl")
        llm = OpenAICompatibleLLM(config.llm)
        self.explainer = ExplanationAgent(llm)
        self.qa_agent = PhysicsQAAgent(llm)

        self._last_simulation_name: str | None = None
        self._last_analysis = None

    def available_simulations(self) -> list[str]:
        """Return discoverable simulation names."""

        return self.registry.names()

    def run_full_pipeline(self, simulation_name: str, parameters: dict[str, Any], verbosity: str) -> PipelineResult:
        """Execute full autonomous workflow and return structured result."""

        sim = self.registry.get(simulation_name)
        merged_parameters = {**sim.default_parameters(), **parameters}
        run_meta, data = self.runner.run(simulation_name, parameters)
        if data is None:
            raise RuntimeError(run_meta.error or "Simulation failed without error detail.")

        analysis = self.analyzer.analyze(data)
        prefix = f"{simulation_name}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        figure_paths = {
            "trajectory": self.plotter.trajectory_plot(data, prefix),
            "energy": self.plotter.energy_vs_time(data, prefix),
            "phase_space": self.plotter.phase_space(data, prefix),
            "distance": self.plotter.distance_vs_time(data, prefix),
            "trajectory_3d": self.plotter.trajectory_3d_projection(data, prefix),
        }

        explanation, exp_latency = self.explainer.explain(simulation_name, analysis, verbosity)
        explanation_2, _ = self.explainer.explain(simulation_name, analysis, verbosity)
        consistency = self.metrics.explanation_consistency(explanation.explanation, explanation_2.explanation)

        report_path = self.reporter.create_report(
            simulation_name=simulation_name,
            parameters={k: v for k, v in merged_parameters.items()},
            run_meta=run_meta,
            analysis=analysis,
            explanation=explanation,
            figure_paths=figure_paths,
        )

        eval_metrics = {
            "simulation_runtime_seconds": run_meta.runtime_seconds,
            "numerical_error_relative_drift": analysis.energy.relative_drift,
            "agent_latency_seconds": exp_latency,
            "explanation_consistency": consistency,
        }
        self.metrics.record({"simulation": simulation_name, **eval_metrics})

        self._last_simulation_name = simulation_name
        self._last_analysis = analysis

        return PipelineResult(
            timestamp_utc=datetime.now(timezone.utc),
            run_meta=run_meta,
            analysis=analysis,
            explanation=explanation,
            figure_paths=figure_paths,
            report_path=report_path,
            evaluation_metrics=eval_metrics,
        )

    def answer_question(self, question: str) -> QAResult:
        """Answer a physics question against the latest run context."""

        if self._last_simulation_name is None or self._last_analysis is None:
            raise RuntimeError("No simulation context found. Run pipeline first.")
        qa, qa_latency = self.qa_agent.answer(question, self._last_simulation_name, self._last_analysis)
        self.metrics.record(
            {
                "simulation": self._last_simulation_name,
                "qa_latency_seconds": qa_latency,
                "qa_question_length": len(question),
            }
        )
        return qa
