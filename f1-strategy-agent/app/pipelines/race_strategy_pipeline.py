"""End-to-end race strategy pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.agents.insight_agent import StrategyInsightGenerator
from app.agents.qa_agent import QAContext, StrategyQAAgent
from app.data.data_loader import RaceDataLoader
from app.simulation.degradation import TireDegradationModel
from app.simulation.evaluation import check_strategy_consistency, log_runtime_metric, time_call
from app.simulation.simulator import PitStrategySimulator
from app.tools.llm_client import LLMConfig, OpenAICompatibleLLM
from app.pipelines.report_generator import build_markdown_report

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class PipelineArtifacts:
    """Output objects from pipeline execution."""

    report_path: Path
    simulations_df: pd.DataFrame
    qa_agent: StrategyQAAgent
    qa_context: QAContext


class RaceStrategyPipeline:
    """Run data -> model -> simulation -> insights -> report workflow."""

    def __init__(
        self,
        cache_dir: Path,
        reports_dir: Path,
        prompts_dir: Path,
        llm_cfg: LLMConfig | None = None,
    ) -> None:
        self.loader = RaceDataLoader(cache_dir=cache_dir)
        self.model = TireDegradationModel()
        self.simulator = PitStrategySimulator(model=self.model)
        self.reports_dir = reports_dir
        self.prompts_dir = prompts_dir
        self.llm = OpenAICompatibleLLM(llm_cfg) if llm_cfg and llm_cfg.api_key else None
        self.insight_agent = StrategyInsightGenerator(self.llm, prompts_dir=prompts_dir)
        self.qa_agent = StrategyQAAgent(self.llm)

    def run(self, year: int, gp_name: str, start_position: int = 6, start_compound: str = "MEDIUM") -> PipelineArtifacts:
        """Execute full strategy analysis pipeline and produce report."""
        load_res = time_call(self.loader.load_race_data, year, gp_name)
        race_data = load_res.value
        log_runtime_metric("load_race_data", load_res.runtime_ms)

        self.model.fit_from_laps(race_data.laps)
        strategies = self.simulator.generate_strategy_grid(start_position, start_compound)
        sim_res = time_call(self.simulator.simulate_many, strategies)
        simulations_df = sim_res.value
        log_runtime_metric("simulate_many", sim_res.runtime_ms)

        warnings = check_strategy_consistency(simulations_df)
        for warning in warnings:
            LOGGER.warning("consistency_warning=%s", warning)

        report_dir = self.reports_dir
        report_dir.mkdir(parents=True, exist_ok=True)
        assets_dir = report_dir / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)

        degradation_plot = assets_dir / f"{year}_{gp_name}_degradation.png".replace(" ", "_")
        stint_plot = assets_dir / f"{year}_{gp_name}_stints.png".replace(" ", "_")
        strategy_plot = assets_dir / f"{year}_{gp_name}_strategies.png".replace(" ", "_")
        self._plot_degradation(degradation_plot)
        self._plot_stints(race_data.laps, stint_plot)
        self._plot_strategy(simulations_df, strategy_plot)

        insight = self.insight_agent.generate(
            stints_df=race_data.stints,
            degradation_params={k: vars(v) for k, v in self.model.params.items()},
            simulations_df=simulations_df,
        )
        best_strategy_row = simulations_df.nsmallest(1, "total_time_sec").iloc[0]
        best_strategy_md = (
            "## Best Strategy Simulation\n"
            f"- Strategy: `{best_strategy_row['strategy']}`\n"
            f"- Total time: `{best_strategy_row['total_time_sec']:.2f}s`\n"
            f"- Predicted finish: `P{int(best_strategy_row['pred_finish_pos'])}`\n"
            f"- Pit laps: `{best_strategy_row['pit_laps']}`\n"
        )
        stint_summary = race_data.stints.head(15).to_markdown(index=False)
        race_overview = (
            f"{race_data.metadata.get('event_name', gp_name)} ({race_data.metadata.get('location', '')}) "
            f"with {len(race_data.laps)} validated laps and {len(race_data.pit_stops)} pit events."
        )
        report_md = build_markdown_report(
            year=year,
            gp_name=gp_name,
            race_overview=race_overview,
            stint_summary_md=stint_summary,
            best_strategy_md=best_strategy_md,
            insight=insight,
            degradation_plot_path=degradation_plot,
            stint_plot_path=stint_plot,
            strategy_plot_path=strategy_plot,
        )
        report_path = report_dir / f"{year}_{gp_name.replace(' ', '_')}.md"
        report_path.write_text(report_md, encoding="utf-8")
        qa_context = QAContext(laps_df=race_data.laps, simulations_df=simulations_df)
        return PipelineArtifacts(
            report_path=report_path,
            simulations_df=simulations_df,
            qa_agent=self.qa_agent,
            qa_context=qa_context,
        )

    def _plot_degradation(self, output_path: Path) -> None:
        ages = np.arange(1, 41)
        fig, ax = plt.subplots(figsize=(8, 4))
        for compound in ["SOFT", "MEDIUM", "HARD"]:
            compounds = np.full_like(ages, compound, dtype=object)
            delta = self.model.predict_delta(ages.astype(float), compounds)
            ax.plot(ages, delta, label=compound)
        ax.set_title("Tire Degradation Curves")
        ax.set_xlabel("Tyre Age (laps)")
        ax.set_ylabel("Delta vs baseline (s)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

    def _plot_stints(self, laps_df: pd.DataFrame, output_path: Path) -> None:
        fig, ax = plt.subplots(figsize=(9, 4))
        if laps_df.empty:
            ax.text(0.5, 0.5, "No lap data", ha="center", va="center")
        else:
            for driver in laps_df["Driver"].dropna().astype(str).unique()[:5]:
                subset = laps_df[laps_df["Driver"] == driver]
                ax.plot(subset["LapNumber"], subset["LapTimeSeconds"], label=driver, alpha=0.8)
        ax.set_title("Stint Lap Times")
        ax.set_xlabel("Lap")
        ax.set_ylabel("Lap Time (s)")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

    def _plot_strategy(self, sim_df: pd.DataFrame, output_path: Path) -> None:
        fig, ax = plt.subplots(figsize=(9, 4))
        top = sim_df.nsmallest(20, "total_time_sec")
        ax.bar(range(len(top)), top["total_time_sec"], color="#d90429")
        ax.set_title("Top Strategy Comparison")
        ax.set_xlabel("Strategy rank")
        ax.set_ylabel("Total Race Time (s)")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)

