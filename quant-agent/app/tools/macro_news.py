"""Macro news retrieval and summarization tool."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import yfinance as yf

from app.agents.llm import LLMClient
from app.models import MacroSummary
from app.prompts.templates import MACRO_SUMMARY_PROMPT

LOGGER = logging.getLogger(__name__)


class MacroNewsSummarizerTool:
    """Fetch macro-relevant headlines and produce structured summaries."""

    def __init__(self, llm_client: LLMClient, keywords: list[str], max_items: int = 12) -> None:
        self.llm_client = llm_client
        self.keywords = [k.lower() for k in keywords]
        self.max_items = max_items

    def _fetch_raw_news(self) -> list[dict[str, Any]]:
        """Pull news from yfinance's market index feed."""

        try:
            ticker = yf.Ticker("^GSPC")
            news = ticker.news or []
            return news[: self.max_items * 3]
        except Exception as exc:
            LOGGER.warning("Failed to fetch raw news: %s", exc)
            return []

    def _filter_relevant(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter headlines by macro relevance keywords."""

        relevant: list[dict[str, Any]] = []
        for item in items:
            title = str(item.get("title", "")).lower()
            summary = str(item.get("summary", "")).lower()
            blob = f"{title} {summary}"
            if any(keyword in blob for keyword in self.keywords):
                relevant.append(item)
            if len(relevant) >= self.max_items:
                break
        return relevant

    def summarize(self) -> MacroSummary:
        """Return a structured macro summary from relevant news items."""

        raw_news = self._fetch_raw_news()
        relevant_news = self._filter_relevant(raw_news)

        headlines = [str(item.get("title", "")) for item in relevant_news if item.get("title")]
        if not headlines:
            return MacroSummary(
                summary_date=date.today(),
                themes=["No high-confidence macro headlines available"],
                sentiment="neutral",
                key_risks=["Information gap risk"],
                market_moving_events=[],
                source_headlines=[],
            )

        prompt = MACRO_SUMMARY_PROMPT.format(headlines="\n".join(f"- {h}" for h in headlines))
        parsed = self.llm_client.invoke_json(prompt)

        if not parsed:
            return MacroSummary(
                summary_date=date.today(),
                themes=["Liquidity and policy expectations remain focal"],
                sentiment="neutral",
                key_risks=["Macro narrative uncertainty"],
                market_moving_events=headlines[:3],
                source_headlines=headlines,
            )

        return MacroSummary(
            summary_date=date.today(),
            themes=parsed.get("themes", []),
            sentiment=parsed.get("sentiment", "neutral"),
            key_risks=parsed.get("key_risks", []),
            market_moving_events=parsed.get("market_moving_events", []),
            source_headlines=headlines,
        )
