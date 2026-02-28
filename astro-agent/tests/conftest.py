"""Shared test fixtures."""

from __future__ import annotations

import pytest

from app.analysis.metrics import SimulationAnalyzer
from app.simulations.two_body import TwoBodySimulation


@pytest.fixture()
def two_body_data():
    """Fixture-like helper for two-body sample data."""

    sim = TwoBodySimulation()
    params = sim.default_parameters()
    params.update({"duration": 4.0, "dt": 0.002})
    return sim.run(params)


@pytest.fixture()
def analyzer():
    """Fixture-like helper for analysis module."""

    return SimulationAnalyzer()
