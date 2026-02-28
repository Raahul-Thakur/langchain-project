"""Tests for race data loader normalization logic."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

import app.data.data_loader as loader_mod
from app.data.data_loader import RaceDataLoader


@dataclass
class _FakeEvent:
    EventName: str = "Test GP"
    Country: str = "Testland"
    Location: str = "Test City"


class _FakeSession:
    def __init__(self) -> None:
        self.event = _FakeEvent()
        self.name = "Race"
        self.laps = pd.DataFrame(
            {
                "Driver": ["AAA", "AAA", "AAA", "BBB", "BBB"],
                "LapNumber": [1, 2, 3, 1, 2],
                "LapTime": pd.to_timedelta([91.1, 91.6, 92.0, 92.8, 93.1], unit="s"),
                "Stint": [1, 1, 2, 1, 1],
                "Compound": ["MEDIUM", "MEDIUM", "HARD", "SOFT", "SOFT"],
                "TyreLife": [1, 2, 1, 1, 2],
                "Position": [6, 6, 7, 12, 12],
                "PitInTime": [pd.NaT, pd.NaT, pd.to_timedelta(100, unit="s"), pd.NaT, pd.NaT],
            }
        )

    def load(self, **_: object) -> None:
        return None


class _FakeFastF1:
    class Cache:
        @staticmethod
        def enable_cache(_: str) -> None:
            return None

    @staticmethod
    def get_session(_: int, __: str, ___: str) -> _FakeSession:
        return _FakeSession()


def test_data_loader_extracts_laps_stints_and_pits(monkeypatch) -> None:
    monkeypatch.setattr(loader_mod, "fastf1", _FakeFastF1)
    loader = RaceDataLoader(cache_dir=Path(".tmp_cache"))
    race = loader.load_race_data(2024, "Test GP")
    assert not race.laps.empty
    assert not race.stints.empty
    assert set(race.pit_stops.columns) == {"Driver", "PitLap", "FromStint", "ToStint"}

