"""Simple orbital decay model under linear drag and gravity."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseSimulation, SimulationData


class OrbitalDecaySimulation(BaseSimulation):
    """A test-mass orbiting a star with weak velocity-proportional drag."""

    name = "orbital_decay"
    description = "Central gravity with linear drag, integrated by semi-implicit split-step."

    def default_parameters(self) -> dict[str, Any]:
        return {
            "G": 1.0,
            "star_mass": 10.0,
            "planet_mass": 1.0,
            "r0": 2.0,
            "v0": 2.0,
            "drag_gamma": 0.02,
            "dt": 0.0015,
            "duration": 8.0,
            "softening": 1e-4,
        }

    def validate_parameters(self, parameters: dict[str, Any]) -> None:
        for key in ("star_mass", "planet_mass", "r0", "v0", "dt", "duration"):
            if float(parameters[key]) <= 0:
                raise ValueError(f"{key} must be positive.")
        if float(parameters["drag_gamma"]) < 0:
            raise ValueError("drag_gamma must be non-negative.")

    def _gravity(self, position: np.ndarray, gm: float, eps: float) -> np.ndarray:
        r2 = float(np.dot(position, position) + eps**2)
        return -gm * position * (r2 ** -1.5)

    def run(self, parameters: dict[str, Any]) -> SimulationData:
        p = {**self.default_parameters(), **parameters}
        self.validate_parameters(p)

        g_const = float(p["G"])
        m_star = float(p["star_mass"])
        m_planet = float(p["planet_mass"])
        r0 = float(p["r0"])
        v0 = float(p["v0"])
        gamma = float(p["drag_gamma"])
        dt = float(p["dt"])
        duration = float(p["duration"])
        eps = float(p["softening"])

        n_steps = int(np.floor(duration / dt)) + 1
        time = np.linspace(0.0, dt * (n_steps - 1), n_steps, dtype=np.float64)
        masses = np.array([m_star, m_planet], dtype=np.float64)
        positions = np.zeros((n_steps, 2, 2), dtype=np.float64)
        velocities = np.zeros_like(positions)

        positions[0, 1] = np.array([r0, 0.0], dtype=np.float64)
        velocities[0, 1] = np.array([0.0, v0], dtype=np.float64)

        gm = g_const * m_star
        drag_factor = np.exp(-0.5 * gamma * dt)

        for i in range(1, n_steps):
            v_half = velocities[i - 1, 1] * drag_factor
            a_grav = self._gravity(positions[i - 1, 1], gm, eps)
            v_half = v_half + 0.5 * dt * a_grav
            positions[i, 1] = positions[i - 1, 1] + dt * v_half
            a_new = self._gravity(positions[i, 1], gm, eps)
            v_next = v_half + 0.5 * dt * a_new
            velocities[i, 1] = v_next * drag_factor

        out = SimulationData(
            time=time,
            positions=positions,
            velocities=velocities,
            masses=masses,
            metadata={
                "dimensions": 2,
                "integrator": "split_drag_verlet",
                "G": g_const,
                "softening": eps,
                "drag_gamma": gamma,
                "units": "dimensionless",
            },
        )
        out.validate()
        return out
