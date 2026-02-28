"""Evaluation hooks for quality and latency metrics."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from app.models import TradeHypothesis


@dataclass
class RuntimeTracker:
    """Track runtime metrics for critical pipeline segments."""

    marks: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def measure(self, key: str):
        """Context manager to track elapsed milliseconds."""

        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            self.marks[key] = elapsed


def hypothesis_validity_rate(hypotheses: list[TradeHypothesis], expected: int) -> float:
    """Compute validity rate against expected hypothesis count."""

    if expected <= 0:
        return 1.0
    return min(len(hypotheses) / expected, 1.0)
