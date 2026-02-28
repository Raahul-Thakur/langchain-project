"""Natural-language strategy Q&A agent."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import time
from typing import Callable

import pandas as pd

from app.simulation.evaluation import log_runtime_metric
from app.tools.llm_client import OpenAICompatibleLLM
from app.tools.strategy_tools import best_pit_window, compound_degradation_summary, undercut_power

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class QAContext:
    """Context tables for answering strategy questions."""

    laps_df: pd.DataFrame
    simulations_df: pd.DataFrame


class StrategyQAAgent:
    """LangChain-style tool orchestration for strategy Q&A."""

    def __init__(self, llm: OpenAICompatibleLLM | None) -> None:
        self.llm = llm
        self.tools: dict[str, Callable[[QAContext], str]] = {
            "undercut": self._tool_undercut,
            "pit_window": self._tool_pit_window,
            "two_stop_vs_winner": self._tool_two_stop_vs_winner,
            "compound_compare": self._tool_compound_compare,
        }

    def answer(self, question: str, ctx: QAContext) -> dict[str, str | list[str] | float]:
        """Answer strategy question with tool usage trace."""
        start = time.perf_counter()
        route = self._route(question)
        tool_output = self.tools[route](ctx)
        LOGGER.info("qa_tool=%s question=%s", route, question)
        if self.llm is None:
            answer = tool_output
        else:
            answer = self._llm_summarize(question, tool_output)
        latency_ms = (time.perf_counter() - start) * 1000.0
        log_runtime_metric("qa_latency", latency_ms)
        return {"answer": answer, "tools_used": [route], "latency_ms": latency_ms}

    def _route(self, question: str) -> str:
        q = question.lower()
        if "undercut" in q or "overcut" in q:
            return "undercut"
        if "pit window" in q or "optimal pit" in q:
            return "pit_window"
        if "two-stop" in q or "two stop" in q:
            return "two_stop_vs_winner"
        if "soft" in q or "medium" in q or "hard" in q or "degradation" in q:
            return "compound_compare"
        return "pit_window"

    def _tool_undercut(self, ctx: QAContext) -> str:
        value = undercut_power(ctx.laps_df)
        return f"Estimated undercut gain is {value:.2f}s over first 3 laps after the stop."

    def _tool_pit_window(self, ctx: QAContext) -> str:
        window = best_pit_window(ctx.simulations_df, lower=8, upper=45)
        if window is None:
            return "Insufficient simulation outputs to estimate pit window."
        return f"Optimal first-stop pit window clusters around laps {window[0]}-{window[1]}."

    def _tool_two_stop_vs_winner(self, ctx: QAContext) -> str:
        if ctx.simulations_df.empty:
            return "No simulation results available."
        winner = ctx.simulations_df.nsmallest(1, "total_time_sec").iloc[0]
        two_stop = ctx.simulations_df[ctx.simulations_df["pit_stop_count"] == 2]
        if two_stop.empty:
            return "No two-stop scenarios were simulated."
        best_two = two_stop.nsmallest(1, "total_time_sec").iloc[0]
        gap = best_two["total_time_sec"] - winner["total_time_sec"]
        verdict = "could beat" if gap < 0 else "was slower than"
        return (
            f"Best two-stop ({best_two['strategy']}) {verdict} the overall best strategy by {abs(gap):.2f}s."
        )

    def _tool_compound_compare(self, ctx: QAContext) -> str:
        summary = compound_degradation_summary(ctx.laps_df)
        if summary.empty:
            return "No reliable compound degradation comparison available."
        return f"Compound degradation slopes (sec/lap): {summary.to_dict(orient='records')}"

    def _llm_summarize(self, question: str, tool_output: str) -> str:
        prompt = json.dumps({"question": question, "tool_output": tool_output})
        return self.llm.complete(
            system_prompt="You are an F1 strategist. Respond in <=90 words with direct conclusions.",
            user_prompt=prompt,
            temperature=0.1,
        )

