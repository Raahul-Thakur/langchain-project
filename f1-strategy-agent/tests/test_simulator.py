"""Tests for pit strategy simulator."""

from __future__ import annotations

from app.simulation.degradation import TireDegradationModel
from app.simulation.simulator import PitStrategySimulator, SimulatorConfig, StrategySpec


def test_simulator_returns_sorted_results() -> None:
    model = TireDegradationModel()
    sim = PitStrategySimulator(model, SimulatorConfig(race_laps=20))
    strategies = [
        StrategySpec(name="s1", start_position=8, pit_laps=[10], compounds=["MEDIUM", "HARD"]),
        StrategySpec(name="s2", start_position=8, pit_laps=[8, 15], compounds=["SOFT", "MEDIUM", "SOFT"]),
    ]
    out = sim.simulate_many(strategies)
    assert len(out) == 2
    assert out["total_time_sec"].is_monotonic_increasing
    assert set(out.columns) >= {"strategy", "pit_laps", "total_time_sec", "pred_finish_pos"}


def test_strategy_grid_contains_one_and_two_stop() -> None:
    model = TireDegradationModel()
    sim = PitStrategySimulator(model, SimulatorConfig(race_laps=30))
    grid = sim.generate_strategy_grid(start_position=6, start_compound="MEDIUM")
    assert any(len(s.pit_laps) == 1 for s in grid)
    assert any(len(s.pit_laps) == 2 for s in grid)

