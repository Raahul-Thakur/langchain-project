"""Vectorized pit strategy simulation engine."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import logging

import numpy as np
import pandas as pd

from app.simulation.degradation import TireDegradationModel

LOGGER = logging.getLogger(__name__)

COMPOUND_TO_CODE = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
CODE_TO_COMPOUND = {v: k for k, v in COMPOUND_TO_CODE.items()}


@dataclass(slots=True)
class StrategySpec:
    """Strategy definition for one simulated run."""

    name: str
    start_position: int
    pit_laps: list[int]
    compounds: list[str]


@dataclass(slots=True)
class SimulatorConfig:
    """Simulation config values."""

    race_laps: int = 57
    base_lap_time_sec: float = 90.0
    pit_loss_sec: float = 21.5
    undercut_gain_per_lap: float = 0.25
    positions_time_gap_sec: float = 2.2


class PitStrategySimulator:
    """Fast vectorized race simulator."""

    def __init__(self, model: TireDegradationModel, config: SimulatorConfig | None = None) -> None:
        self.model = model
        self.config = config or SimulatorConfig()

    def generate_strategy_grid(
        self,
        start_position: int,
        start_compound: str,
        race_laps: int | None = None,
    ) -> list[StrategySpec]:
        """Generate one-stop and two-stop candidate strategies."""
        laps = race_laps or self.config.race_laps
        strategies: list[StrategySpec] = []
        for lap in range(max(10, laps // 4), min(laps - 10, 36)):
            next_compound = "HARD" if start_compound.upper() != "HARD" else "MEDIUM"
            strategies.append(
                StrategySpec(
                    name=f"one_stop_{lap}",
                    start_position=start_position,
                    pit_laps=[lap],
                    compounds=[start_compound.upper(), next_compound],
                )
            )
        for lap1, lap2 in itertools.product(range(10, 28), range(28, laps - 6)):
            if lap2 <= lap1 + 8:
                continue
            strategies.append(
                StrategySpec(
                    name=f"two_stop_{lap1}_{lap2}",
                    start_position=start_position,
                    pit_laps=[lap1, lap2],
                    compounds=[start_compound.upper(), "MEDIUM", "SOFT"],
                )
            )
        return strategies

    def simulate_many(self, strategies: list[StrategySpec]) -> pd.DataFrame:
        """Simulate multiple strategies in vectorized form."""
        if not strategies:
            return pd.DataFrame()

        n = len(strategies)
        race_laps = self.config.race_laps
        max_stops = max(len(s.pit_laps) for s in strategies)
        max_stints = max_stops + 1
        lap_numbers = np.arange(1, race_laps + 1)

        pit_laps = np.full((n, max_stops), race_laps + 1, dtype=int)
        compound_codes = np.full((n, max_stints), COMPOUND_TO_CODE["MEDIUM"], dtype=int)
        start_positions = np.zeros(n, dtype=int)
        names: list[str] = []

        for i, strategy in enumerate(strategies):
            names.append(strategy.name)
            start_positions[i] = strategy.start_position
            stops = np.asarray(strategy.pit_laps, dtype=int)
            pit_laps[i, : len(stops)] = stops
            compounds = [COMPOUND_TO_CODE.get(c.upper(), COMPOUND_TO_CODE["MEDIUM"]) for c in strategy.compounds]
            compound_codes[i, : len(compounds)] = compounds

        stint_idx = (lap_numbers[None, :, None] > pit_laps[:, None, :]).sum(axis=2)
        boundaries = np.concatenate([np.zeros((n, 1), dtype=int), pit_laps], axis=1)
        last_pit_lap = np.take_along_axis(boundaries, stint_idx, axis=1)
        tyre_age = lap_numbers[None, :] - last_pit_lap
        lap_compound_codes = np.take_along_axis(compound_codes, stint_idx, axis=1)
        lap_compounds = np.vectorize(CODE_TO_COMPOUND.get)(lap_compound_codes)

        delta = self.model.predict_delta(tyre_age.astype(float), lap_compounds.astype(str))
        pit_events = (lap_numbers[None, :, None] == pit_laps[:, None, :]).any(axis=2)
        undercut_effect = pit_events.sum(axis=1) * 2 * self.config.undercut_gain_per_lap
        total_time_sec = (
            self.config.base_lap_time_sec * race_laps
            + delta.sum(axis=1)
            + pit_events.sum(axis=1) * self.config.pit_loss_sec
            - undercut_effect
        )
        field_reference = np.percentile(total_time_sec, 40)
        pred_finish_pos = np.clip(
            np.rint(start_positions + (total_time_sec - field_reference) / self.config.positions_time_gap_sec).astype(int),
            1,
            20,
        )

        output = pd.DataFrame(
            {
                "strategy": names,
                "pit_stop_count": (pit_laps <= race_laps).sum(axis=1),
                "pit_laps": [list(row[row <= race_laps]) for row in pit_laps],
                "total_time_sec": total_time_sec,
                "pred_finish_pos": pred_finish_pos,
                "undercut_effect_sec": undercut_effect,
                "start_position": start_positions,
            }
        ).sort_values("total_time_sec")
        return output.reset_index(drop=True)

