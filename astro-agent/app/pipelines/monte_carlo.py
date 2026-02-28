"""Monte Carlo parameter sweep utility."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.analysis.metrics import SimulationAnalyzer
from app.simulations.registry import SimulationRegistry
from app.tools.simulation_runner import SimulationRunner


def run_monte_carlo_sweep(
    simulation_name: str,
    base_parameters: dict[str, Any],
    sweep_ranges: dict[str, tuple[float, float]],
    n_runs: int = 16,
    output_csv: str | Path = "reports/monte_carlo_sweep.csv",
) -> str:
    """Run a randomized parameter sweep and save summary metrics to CSV."""

    registry = SimulationRegistry()
    runner = SimulationRunner(registry)
    analyzer = SimulationAnalyzer()
    rng = np.random.default_rng(123)

    rows: list[dict[str, Any]] = []
    for _ in range(n_runs):
        sampled = dict(base_parameters)
        for k, (low, high) in sweep_ranges.items():
            sampled[k] = float(rng.uniform(low, high))
        meta, data = runner.run(simulation_name, sampled)
        if not meta.success or data is None:
            rows.append({"success": False, "error": meta.error, **sampled})
            continue
        analysis = analyzer.analyze(data)
        rows.append(
            {
                "success": True,
                "runtime_seconds": meta.runtime_seconds,
                "energy_relative_drift": analysis.energy.relative_drift,
                "stability_cv": analysis.stability.distance_cv,
                "stable": analysis.stability.is_stable,
                **sampled,
            }
        )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return str(out_path)

