"""Analysis module tests."""

from __future__ import annotations

from app.analysis.metrics import SimulationAnalyzer
from app.simulations.two_body import TwoBodySimulation


def test_energy_conservation_is_reasonable() -> None:
    sim = TwoBodySimulation()
    params = sim.default_parameters()
    params.update({"duration": 4.0, "dt": 0.0015})
    data = sim.run(params)
    analysis = SimulationAnalyzer().analyze(data)
    assert analysis.energy.relative_drift < 5e-2


def test_analysis_summary_fields(two_body_data) -> None:
    analysis = SimulationAnalyzer().analyze(two_body_data)
    assert "mean_speed" in analysis.summary_stats
    assert analysis.stability.max_radius > 0

