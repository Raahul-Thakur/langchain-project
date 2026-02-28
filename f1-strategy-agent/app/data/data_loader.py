"""FastF1 ingestion and normalization utilities."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from app.data.models import RaceData

LOGGER = logging.getLogger(__name__)

try:
    import fastf1
except ImportError:  # pragma: no cover - dependency/runtime concern
    fastf1 = None


@dataclass(slots=True)
class RaceDataLoader:
    """Load and normalize race data from FastF1."""

    cache_dir: Path

    def __post_init__(self) -> None:
        if fastf1 is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            fastf1.Cache.enable_cache(str(self.cache_dir))

    def load_race_data(self, year: int, gp_name: str, session_type: str = "R") -> RaceData:
        """Load race data and return normalized DataFrames."""
        if fastf1 is None:
            raise RuntimeError("fastf1 is not installed. Install dependencies first.")

        LOGGER.info("Loading session %s %s (%s)", year, gp_name, session_type)
        try:
            session = fastf1.get_session(year, gp_name, session_type)
            session.load(telemetry=False, laps=True, weather=False, messages=False)
        except Exception as exc:  # pragma: no cover - network/runtime
            raise RuntimeError(f"Failed to load FastF1 session for {year} {gp_name}: {exc}") from exc

        laps = self._extract_laps(session)
        stints = self._extract_stints(laps)
        pit_stops = self._extract_pit_stops(laps)
        metadata = {
            "event_name": str(getattr(session.event, "EventName", gp_name)),
            "country": str(getattr(session.event, "Country", "")),
            "location": str(getattr(session.event, "Location", "")),
            "session_name": str(getattr(session, "name", "Race")),
        }
        return RaceData(
            year=year,
            gp_name=gp_name,
            laps=laps,
            stints=stints,
            pit_stops=pit_stops,
            metadata=metadata,
        )

    def _extract_laps(self, session: Any) -> pd.DataFrame:
        laps_raw = session.laps.copy()
        if laps_raw.empty:
            LOGGER.warning("Session contains no laps")
            return pd.DataFrame(
                columns=[
                    "Driver",
                    "LapNumber",
                    "LapTimeSeconds",
                    "Stint",
                    "Compound",
                    "TyreLife",
                    "Position",
                    "PitInLap",
                ]
            )

        if "LapTime" in laps_raw.columns:
            laps_raw["LapTimeSeconds"] = laps_raw["LapTime"].dt.total_seconds()
        else:
            laps_raw["LapTimeSeconds"] = pd.NA

        compounds = (
            laps_raw["Compound"].astype(str)
            if "Compound" in laps_raw.columns
            else pd.Series(["UNKNOWN"] * len(laps_raw), index=laps_raw.index)
        )
        laps = pd.DataFrame(
            {
                "Driver": laps_raw.get("Driver"),
                "LapNumber": pd.to_numeric(laps_raw.get("LapNumber"), errors="coerce"),
                "LapTimeSeconds": pd.to_numeric(laps_raw.get("LapTimeSeconds"), errors="coerce"),
                "Stint": pd.to_numeric(laps_raw.get("Stint"), errors="coerce"),
                "Compound": compounds,
                "TyreLife": pd.to_numeric(laps_raw.get("TyreLife"), errors="coerce"),
                "Position": pd.to_numeric(laps_raw.get("Position"), errors="coerce"),
                "PitInLap": laps_raw.get("PitInTime").notna() if "PitInTime" in laps_raw.columns else False,
            }
        )
        laps["Stint"] = laps["Stint"].fillna(
            laps.groupby("Driver")["PitInLap"].cumsum() + 1
        )
        laps["TyreLife"] = laps["TyreLife"].fillna(
            laps.groupby(["Driver", "Stint"]).cumcount() + 1
        )
        laps = laps.dropna(subset=["Driver", "LapNumber", "LapTimeSeconds"]).sort_values(
            ["Driver", "LapNumber"]
        )
        return laps.reset_index(drop=True)

    def _extract_stints(self, laps: pd.DataFrame) -> pd.DataFrame:
        if laps.empty:
            return pd.DataFrame(
                columns=[
                    "Driver",
                    "Stint",
                    "Compound",
                    "StartLap",
                    "EndLap",
                    "LapCount",
                    "MeanLapTime",
                ]
            )

        grouped = laps.groupby(["Driver", "Stint", "Compound"], as_index=False).agg(
            StartLap=("LapNumber", "min"),
            EndLap=("LapNumber", "max"),
            LapCount=("LapNumber", "count"),
            MeanLapTime=("LapTimeSeconds", "mean"),
        )
        return grouped.sort_values(["Driver", "Stint"]).reset_index(drop=True)

    def _extract_pit_stops(self, laps: pd.DataFrame) -> pd.DataFrame:
        if laps.empty:
            return pd.DataFrame(columns=["Driver", "PitLap", "FromStint", "ToStint"])

        stints = laps[["Driver", "LapNumber", "Stint"]].copy()
        stints["PrevStint"] = stints.groupby("Driver")["Stint"].shift(1)
        changes = stints[stints["Stint"] > stints["PrevStint"]].copy()
        if changes.empty:
            return pd.DataFrame(columns=["Driver", "PitLap", "FromStint", "ToStint"])

        return pd.DataFrame(
            {
                "Driver": changes["Driver"].astype(str),
                "PitLap": changes["LapNumber"].astype(int) - 1,
                "FromStint": changes["PrevStint"].astype(int),
                "ToStint": changes["Stint"].astype(int),
            }
        ).reset_index(drop=True)
