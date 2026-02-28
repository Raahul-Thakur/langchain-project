"""Daily research brief generation pipeline."""

from __future__ import annotations

import json
import logging
import time
from datetime import date
from pathlib import Path

from app.agents.llm import LLMClient
from app.models import EvaluationMetrics
from app.prompts.templates import BRIEF_PROMPT

LOGGER = logging.getLogger(__name__)


class DailyResearchPipeline:
    """Generate and persist institutional style daily quant briefs."""

    def __init__(self, llm_client: LLMClient, report_dir: Path) -> None:
        self.llm_client = llm_client
        self.report_dir = report_dir
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def _fallback_report(self, payload: dict[str, object]) -> str:
        macro = payload.get("macro_summary", {})
        ideas = payload.get("hypotheses", [])
        backtests = payload.get("backtest_results", [])

        lines = [
            f"# Daily Quant Research Brief - {payload.get('as_of')}",
            "",
            "## Market Overview",
            "- Coverage universe: " + ", ".join({idea.get("asset", "N/A") for idea in ideas}) if ideas else "- No validated assets.",
            "",
            "## Macro Summary",
            f"- Sentiment: {macro.get('sentiment', 'neutral')}",
            "- Themes: " + ", ".join(macro.get("themes", [])),
            "- Key Risks: " + ", ".join(macro.get("key_risks", [])),
            "",
            "## Trade Hypotheses",
        ]

        for idx, idea in enumerate(ideas, start=1):
            lines.extend(
                [
                    f"{idx}. **{idea.get('asset')}** | {idea.get('direction')} | hold {idea.get('holding_period_days')}d",
                    f"   - Rationale: {idea.get('rationale')}",
                    "   - Risks: " + ", ".join(idea.get("risk_factors", [])),
                ]
            )

        lines.append("")
        lines.append("## Backtest Results")
        for result in backtests:
            lines.append(
                f"- {result.get('asset')}: cumret={result.get('cumulative_return'):.2%}, "
                f"sharpe={result.get('sharpe_ratio'):.2f}, mdd={result.get('max_drawdown'):.2%}, "
                f"win={result.get('win_rate'):.2%}"
            )

        lines.extend(
            [
                "",
                "## Risk Commentary",
                "- Validate data quality before execution.",
                "- Monitor regime shifts and concentration risk.",
            ]
        )
        return "\n".join(lines)

    def generate_report(self, payload: dict[str, object], metrics: EvaluationMetrics) -> Path:
        """Render and save markdown brief; update latency metrics."""

        start = time.perf_counter()
        prompt = BRIEF_PROMPT.format(payload=json.dumps(payload, indent=2))
        llm_markdown = self.llm_client.invoke_text(prompt)

        markdown = llm_markdown if llm_markdown.strip() else self._fallback_report(payload)
        report_path = self.report_dir / f"{date.today()}.md"
        report_path.write_text(markdown, encoding="utf-8")

        metrics.report_generation_latency_ms = (time.perf_counter() - start) * 1000
        LOGGER.info("Saved report to %s", report_path)
        return report_path
