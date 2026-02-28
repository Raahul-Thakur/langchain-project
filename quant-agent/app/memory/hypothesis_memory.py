"""Persistent memory store for generated hypotheses and outcomes."""

from __future__ import annotations

import json
from pathlib import Path

from app.models import BacktestReport, TradeHypothesis


class HypothesisMemory:
    """Store generated hypotheses and outcomes for iterative improvement."""

    def __init__(self, memory_file: Path = Path("app/memory/history.json")) -> None:
        self.memory_file = memory_file
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.memory_file.exists():
            self.memory_file.write_text("[]", encoding="utf-8")

    def append(self, hypothesis: TradeHypothesis, report: BacktestReport) -> None:
        """Append a hypothesis/outcome tuple to local memory."""

        history = json.loads(self.memory_file.read_text(encoding="utf-8"))
        history.append(
            {
                "hypothesis": hypothesis.model_dump(),
                "backtest": report.model_dump(),
            }
        )
        self.memory_file.write_text(json.dumps(history, indent=2), encoding="utf-8")

    def recent(self, n: int = 5) -> list[dict]:
        """Return most recent memory entries."""

        history = json.loads(self.memory_file.read_text(encoding="utf-8"))
        return history[-n:]
