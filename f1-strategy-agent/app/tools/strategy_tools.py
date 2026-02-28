"""Stateless strategy analysis tools used by the agent."""

from __future__ import annotations

import numpy as np
import pandas as pd


def undercut_power(laps_df: pd.DataFrame, window_laps: int = 3) -> float:
    """Estimate average undercut gain from stint transitions."""
    if laps_df.empty:
        return 0.0
    ordered = laps_df.sort_values(["Driver", "LapNumber"]).copy()
    ordered["PrevStint"] = ordered.groupby("Driver")["Stint"].shift(1)
    pit_rows = ordered[ordered["Stint"] > ordered["PrevStint"]]
    if pit_rows.empty:
        return 0.0
    gains: list[float] = []
    for _, pit in pit_rows.iterrows():
        drv = pit["Driver"]
        lap = int(pit["LapNumber"])
        before = ordered[(ordered["Driver"] == drv) & (ordered["LapNumber"].between(lap - window_laps, lap - 1))]
        after = ordered[(ordered["Driver"] == drv) & (ordered["LapNumber"].between(lap, lap + window_laps - 1))]
        if before.empty or after.empty:
            continue
        gains.append(float(before["LapTimeSeconds"].mean() - after["LapTimeSeconds"].mean()))
    return float(np.mean(gains)) if gains else 0.0


def compound_degradation_summary(laps_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize degradation slope by compound using linear fit."""
    if laps_df.empty:
        return pd.DataFrame(columns=["compound", "slope_sec_per_lap"])
    laps = laps_df.dropna(subset=["Compound", "TyreLife", "LapTimeSeconds"]).copy()
    laps["Compound"] = laps["Compound"].astype(str).str.upper()
    rows: list[dict[str, float | str]] = []
    for compound, subset in laps.groupby("Compound"):
        if len(subset) < 5:
            continue
        x = subset["TyreLife"].to_numpy(dtype=float)
        y = subset["LapTimeSeconds"].to_numpy(dtype=float)
        slope = np.polyfit(x, y, 1)[0]
        rows.append({"compound": compound, "slope_sec_per_lap": float(slope)})
    return pd.DataFrame(rows).sort_values("slope_sec_per_lap", ascending=False).reset_index(drop=True)


def best_pit_window(sim_df: pd.DataFrame, lower: int, upper: int) -> tuple[int, int] | None:
    """Return pit window in which top strategies cluster."""
    if sim_df.empty:
        return None
    top = sim_df.nsmallest(max(5, min(20, len(sim_df) // 8)), "total_time_sec")
    first_pits = top["pit_laps"].apply(lambda x: x[0] if x else np.nan).dropna().astype(int)
    if first_pits.empty:
        return None
    median = int(first_pits.median())
    return max(lower, median - 2), min(upper, median + 2)

