"""Data models for race inputs."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(slots=True)
class RaceData:
    """Normalized race data container."""

    year: int
    gp_name: str
    laps: pd.DataFrame
    stints: pd.DataFrame
    pit_stops: pd.DataFrame
    metadata: dict[str, str]

