"""LLM-powered strategy insight generation."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from app.tools.llm_client import OpenAICompatibleLLM

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class StrategyInsight:
    """Structured strategy insights."""

    key_takeaway: str
    recommended_pit_window: str
    risk_factors: list[str]
    alternative_strategy: str
    summary: str


class StrategyInsightGenerator:
    """Generate professional strategy summaries from simulation outputs."""

    def __init__(self, llm: OpenAICompatibleLLM | None, prompts_dir: Path) -> None:
        self.llm = llm
        self.system_prompt = (prompts_dir / "insight_system.txt").read_text(encoding="utf-8")

    def generate(
        self,
        stints_df: pd.DataFrame,
        degradation_params: dict[str, Any],
        simulations_df: pd.DataFrame,
    ) -> StrategyInsight:
        """Generate insight JSON and summary text."""
        top_strategies = simulations_df.nsmallest(5, "total_time_sec").to_dict(orient="records")
        payload = {
            "stints_head": stints_df.head(20).to_dict(orient="records"),
            "degradation_params": degradation_params,
            "top_strategies": top_strategies,
        }
        if self.llm is None:
            return self._heuristic_fallback(simulations_df)

        try:
            result = self.llm.complete_json(
                system_prompt=self.system_prompt,
                user_prompt=json.dumps(payload),
            )
            return StrategyInsight(
                key_takeaway=result.get("key_takeaway", "Strategy field spread is narrow."),
                recommended_pit_window=result.get("recommended_pit_window", "Lap 18-24"),
                risk_factors=result.get("risk_factors", ["Traffic risk", "Pit execution variance"]),
                alternative_strategy=result.get("alternative_strategy", "Late one-stop medium-hard"),
                summary=result.get("summary", "Primary and backup plans are closely matched."),
            )
        except Exception as exc:  # pragma: no cover - remote dependency
            LOGGER.warning("LLM insight call failed, using heuristic fallback: %s", exc)
            return self._heuristic_fallback(simulations_df)

    def _heuristic_fallback(self, simulations_df: pd.DataFrame) -> StrategyInsight:
        if simulations_df.empty:
            return StrategyInsight(
                key_takeaway="No simulation outputs available.",
                recommended_pit_window="Unavailable",
                risk_factors=["Missing simulation data"],
                alternative_strategy="Unavailable",
                summary="Generate simulations before requesting insights.",
            )
        top = simulations_df.nsmallest(1, "total_time_sec").iloc[0]
        pit_laps = top["pit_laps"]
        if pit_laps:
            p1 = pit_laps[0]
            window = f"Lap {max(1, p1 - 2)}-{p1 + 2}"
        else:
            window = "No stop window"
        alt = (
            simulations_df.nsmallest(2, "total_time_sec").iloc[-1]["strategy"]
            if len(simulations_df) > 1
            else top["strategy"]
        )
        return StrategyInsight(
            key_takeaway=f"Best simulated strategy is {top['strategy']} at {top['total_time_sec']:.1f}s total.",
            recommended_pit_window=window,
            risk_factors=["Undercut sensitivity", "Traffic on out-lap", "Pit lane delta uncertainty"],
            alternative_strategy=alt,
            summary="Model recommends prioritizing clean air around the primary pit phase.",
        )
