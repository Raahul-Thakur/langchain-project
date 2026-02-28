"""Simulation correctness tests."""

from __future__ import annotations

import numpy as np

from app.simulations.n_body import NBodySimulation
from app.simulations.orbital_decay import OrbitalDecaySimulation
from app.simulations.two_body import TwoBodySimulation


def test_two_body_output_shapes() -> None:
    sim = TwoBodySimulation()
    data = sim.run(sim.default_parameters())
    assert data.positions.shape[1] == 2
    assert data.velocities.shape == data.positions.shape
    assert data.time.ndim == 1


def test_n_body_particle_count() -> None:
    sim = NBodySimulation()
    data = sim.run({"n_particles": 5, "duration": 0.5, "dt": 0.01})
    assert data.positions.shape[1] == 5
    assert np.all(data.masses > 0)


def test_orbital_decay_reduces_radius() -> None:
    sim = OrbitalDecaySimulation()
    data = sim.run({"drag_gamma": 0.08, "duration": 3.0})
    radius = np.linalg.norm(data.positions[:, 1], axis=1)
    assert radius[-1] < radius[0]

