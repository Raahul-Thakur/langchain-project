"""Evaluation and observability hooks."""

from __future__ import annotations

from dataclasses import dataclass
import time
import logging
import pandas as pd

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class TimedResult:
    """Container for measured runtime."""

    value: object
    runtime_ms: float


def time_call(fn, *args, **kwargs) -> TimedResult:
    """Measure wall-clock execution time in milliseconds."""
    start = time.perf_counter()
    value = fn(*args, **kwargs)
    runtime_ms = (time.perf_counter() - start) * 1000.0
    return TimedResult(value=value, runtime_ms=runtime_ms)


def check_strategy_consistency(results: pd.DataFrame) -> list[str]:
    """Return consistency warnings for strategy outputs."""
    warnings: list[str] = []
    if results.empty:
        return ["No simulation outputs generated"]
    if (results["total_time_sec"] <= 0).any():
        warnings.append("Found non-positive total race times.")
    if (results["pit_stop_count"] < 0).any():
        warnings.append("Found negative pit stop count.")
    if results["pred_finish_pos"].isna().any():
        warnings.append("Some finish positions are missing.")
    return warnings


def log_runtime_metric(metric_name: str, runtime_ms: float) -> None:
    """Log timing metrics."""
    LOGGER.info("metric=%s runtime_ms=%.2f", metric_name, runtime_ms)

