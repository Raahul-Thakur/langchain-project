"""Markdown report generation."""

from __future__ import annotations

from pathlib import Path

from app.agents.insight_agent import StrategyInsight


def build_markdown_report(
    year: int,
    gp_name: str,
    race_overview: str,
    stint_summary_md: str,
    best_strategy_md: str,
    insight: StrategyInsight,
    degradation_plot_path: Path,
    stint_plot_path: Path,
    strategy_plot_path: Path,
) -> str:
    """Render strategy briefing report markdown."""
    return f"""# F1 Strategy Briefing: {year} {gp_name}

## Race Overview
{race_overview}

## Stint Analysis
{stint_summary_md}

## Degradation Chart
![Degradation Curves]({degradation_plot_path.as_posix()})

## Stint Lap Time Trace
![Stint Lap Times]({stint_plot_path.as_posix()})

## Strategy Comparison
![Strategy Comparison]({strategy_plot_path.as_posix()})

{best_strategy_md}

## LLM Strategy Insights (JSON)
```json
{{
  "key_takeaway": "{insight.key_takeaway}",
  "recommended_pit_window": "{insight.recommended_pit_window}",
  "risk_factors": {insight.risk_factors},
  "alternative_strategy": "{insight.alternative_strategy}",
  "summary": "{insight.summary}"
}}
```

## Executive Summary
{insight.summary}
"""

