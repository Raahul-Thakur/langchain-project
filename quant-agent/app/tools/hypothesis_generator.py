"""LLM-assisted trade hypothesis generation."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from app.agents.llm import LLMClient
from app.models import MacroSummary, TradeHypothesis
from app.prompts.templates import HYPOTHESIS_PROMPT

LOGGER = logging.getLogger(__name__)


class TradeHypothesisGenerator:
    """Generate hypotheses from market state and macro context."""

    def __init__(self, llm_client: LLMClient, max_ideas: int = 3) -> None:
        self.llm_client = llm_client
        self.max_ideas = max_ideas

    @staticmethod
    def _market_snapshot(price_data: dict[str, pd.DataFrame]) -> dict[str, Any]:
        snapshot: dict[str, Any] = {}
        for ticker, frame in price_data.items():
            if frame.empty or "close" not in frame.columns:
                continue
            close = frame["close"].dropna()
            if len(close) < 20:
                continue
            ret_20d = float(close.iloc[-1] / close.iloc[-20] - 1)
            vol_20d = float(close.pct_change().dropna().tail(20).std() * (252**0.5))
            snapshot[ticker] = {
                "return_20d": round(ret_20d, 4),
                "vol_20d_ann": round(vol_20d, 4),
                "last_price": round(float(close.iloc[-1]), 4),
            }
        return snapshot

    @staticmethod
    def _fallback_hypotheses(snapshot: dict[str, Any], macro_summary: MacroSummary) -> list[TradeHypothesis]:
        ideas: list[TradeHypothesis] = []
        for ticker, stats in list(snapshot.items())[:3]:
            direction = "long" if stats["return_20d"] >= 0 else "short"
            ideas.append(
                TradeHypothesis(
                    asset=ticker,
                    direction=direction,
                    rationale=(
                        f"20-day momentum is {stats['return_20d']:.2%} with annualized vol "
                        f"{stats['vol_20d_ann']:.2%}; aligned with macro sentiment {macro_summary.sentiment}."
                    ),
                    risk_factors=macro_summary.key_risks[:3],
                    holding_period_days=10,
                )
            )
        return ideas

    def generate(self, price_data: dict[str, pd.DataFrame], macro_summary: MacroSummary) -> list[TradeHypothesis]:
        """Generate structured hypotheses with schema validation and fallback."""

        snapshot = self._market_snapshot(price_data)
        if not snapshot:
            return []

        context = {
            "market_snapshot": snapshot,
            "macro_summary": macro_summary.model_dump(),
        }
        prompt = HYPOTHESIS_PROMPT.format(context=context, max_ideas=self.max_ideas)
        parsed = self.llm_client.invoke_json(prompt)

        if not parsed:
            return self._fallback_hypotheses(snapshot, macro_summary)

        hypotheses_raw = parsed.get("hypotheses", [])
        validated: list[TradeHypothesis] = []
        for item in hypotheses_raw:
            try:
                validated.append(TradeHypothesis(**item))
            except Exception as exc:
                LOGGER.warning("Invalid hypothesis skipped: %s", exc)

        if not validated:
            return self._fallback_hypotheses(snapshot, macro_summary)

        return validated[: self.max_ideas]
