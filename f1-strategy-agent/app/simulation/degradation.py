"""Tire degradation modeling."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class CompoundParams:
    """Compound degradation parameters in seconds."""

    pace_offset: float
    linear: float
    quadratic: float


@dataclass(slots=True)
class TireDegradationModel:
    """Quadratic degradation model per compound."""

    params: dict[str, CompoundParams] = field(
        default_factory=lambda: {
            "SOFT": CompoundParams(pace_offset=-0.25, linear=0.065, quadratic=0.0006),
            "MEDIUM": CompoundParams(pace_offset=0.0, linear=0.048, quadratic=0.00045),
            "HARD": CompoundParams(pace_offset=0.22, linear=0.036, quadratic=0.00035),
        }
    )

    def predict_delta(self, tyre_age: np.ndarray, compounds: np.ndarray) -> np.ndarray:
        """Return lap time delta vs baseline for each lap."""
        compounds_norm = np.char.upper(compounds.astype(str))
        ages = np.asarray(tyre_age, dtype=float)
        output = np.zeros_like(ages, dtype=float)
        for compound, coeffs in self.params.items():
            mask = compounds_norm == compound
            output[mask] = (
                coeffs.pace_offset + coeffs.linear * ages[mask] + coeffs.quadratic * (ages[mask] ** 2)
            )
        unknown_mask = ~np.isin(compounds_norm, list(self.params.keys()))
        if unknown_mask.any():
            output[unknown_mask] = self.params["MEDIUM"].linear * ages[unknown_mask]
        return output

    def fit_from_laps(self, laps_df: pd.DataFrame) -> None:
        """Fit linear/quadratic coefficients from lap data by compound."""
        required = {"Compound", "TyreLife", "LapTimeSeconds"}
        if not required.issubset(laps_df.columns):
            LOGGER.warning("Missing required columns for degradation fit; using defaults")
            return

        baseline = laps_df["LapTimeSeconds"].median()
        laps = laps_df.dropna(subset=["Compound", "TyreLife", "LapTimeSeconds"]).copy()
        laps["Compound"] = laps["Compound"].astype(str).str.upper()
        laps["Delta"] = laps["LapTimeSeconds"] - baseline
        for compound in self.params.keys():
            subset = laps[laps["Compound"] == compound]
            if len(subset) < 8:
                continue
            x = subset["TyreLife"].to_numpy(dtype=float)
            y = subset["Delta"].to_numpy(dtype=float)
            quad, linear, intercept = np.polyfit(x, y, 2)
            self.params[compound] = CompoundParams(
                pace_offset=float(intercept),
                linear=max(float(linear), 0.0),
                quadratic=max(float(quad), 0.0),
            )

