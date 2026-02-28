"""Prompt templates used by the research workflow."""

MACRO_SUMMARY_PROMPT = """
You are a macro strategist. Summarize the following news headlines into JSON.
Return strict JSON with keys:
- themes: list[str]
- sentiment: one of bullish, bearish, neutral
- key_risks: list[str]
- market_moving_events: list[str]

Headlines:
{headlines}
"""

HYPOTHESIS_PROMPT = """
You are a quantitative research analyst.
Given market context, macro summary, and volatility information, produce up to {max_ideas} trade hypotheses.
Return strict JSON with key `hypotheses`, an array of objects with fields:
- asset (str)
- direction (long|short)
- rationale (str)
- risk_factors (list[str])
- holding_period_days (int)

Context:
{context}
"""

BRIEF_PROMPT = """
Create an institutional daily quant brief in Markdown with sections:
1) Market Overview
2) Macro Summary
3) Trade Hypotheses
4) Backtest Results
5) Risk Commentary

Use concise professional language.

Payload:
{payload}
"""
