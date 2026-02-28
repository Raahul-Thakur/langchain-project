"""Evaluation hooks for runtime, error, and agent consistency tracking."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


class MetricsTracker:
    """Append-only metrics logger for future tracing and benchmarking."""

    def __init__(self, metrics_path: str | Path = "reports/metrics.jsonl") -> None:
        self.metrics_path = Path(metrics_path)
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, metrics: dict[str, float | int | str | bool]) -> None:
        """Record a metrics event as one JSON line."""

        payload = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **metrics}
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")
        logger.info("Recorded metrics event to %s", self.metrics_path)

    @staticmethod
    def explanation_consistency(a: str, b: str) -> float:
        """Compute token-level Jaccard similarity between explanations."""

        tokens_a = set(a.lower().split())
        tokens_b = set(b.lower().split())
        if not tokens_a and not tokens_b:
            return 1.0
        return len(tokens_a & tokens_b) / max(1, len(tokens_a | tokens_b))

