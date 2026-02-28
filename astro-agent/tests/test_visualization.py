"""Visualization output tests."""

from __future__ import annotations

from pathlib import Path

from app.simulations.two_body import TwoBodySimulation
from app.visualization.plotter import SimulationPlotter


def test_plot_generation(tmp_path: Path) -> None:
    sim = TwoBodySimulation()
    data = sim.run({"duration": 1.0, "dt": 0.01})
    plotter = SimulationPlotter(tmp_path)

    files = [
        plotter.trajectory_plot(data, "test"),
        plotter.energy_vs_time(data, "test"),
        plotter.phase_space(data, "test"),
        plotter.distance_vs_time(data, "test"),
    ]
    for f in files:
        assert Path(f).exists()

