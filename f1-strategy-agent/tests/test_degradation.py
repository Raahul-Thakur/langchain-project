"""Tests for degradation model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.simulation.degradation import TireDegradationModel


def test_predict_delta_shape_and_order() -> None:
    model = TireDegradationModel()
    ages = np.array([1, 5, 10], dtype=float)
    compounds = np.array(["SOFT", "MEDIUM", "HARD"], dtype=object)
    out = model.predict_delta(ages, compounds)
    assert out.shape == ages.shape
    assert out[0] < out[1]


def test_fit_updates_parameters() -> None:
    model = TireDegradationModel()
    df = pd.DataFrame(
        {
            "Compound": ["SOFT"] * 20,
            "TyreLife": list(range(1, 21)),
            "LapTimeSeconds": [90 + 0.06 * i + 0.0008 * (i**2) for i in range(1, 21)],
        }
    )
    before = model.params["SOFT"].linear
    model.fit_from_laps(df)
    assert model.params["SOFT"].linear != before

