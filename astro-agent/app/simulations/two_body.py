"""Two-body gravitational simulation using velocity-Verlet integration."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseSimulation, SimulationData


class TwoBodySimulation(BaseSimulation):
    """Two-body Newtonian dynamics with stable symplectic stepping."""

    name = "two_body"
    description = "Two-body gravitational orbit with velocity-Verlet integration."

    def default_parameters(self) -> dict[str, Any]:
        return {
            "G": 1.0,
            "m1": 1.0,
            "m2": 1.0,
            "r0": 1.0,
            "v0": 0.7,
            "dt": 0.002,
            "duration": 10.0,
            "softening": 1e-4,
        }

    def validate_parameters(self, parameters: dict[str, Any]) -> None:
        for key in ("m1", "m2", "r0", "dt", "duration"):
            if float(parameters[key]) <= 0:
                raise ValueError(f"{key} must be positive.")
        if float(parameters["softening"]) < 0:
            raise ValueError("softening must be non-negative.")

    def _accelerations(self, positions: np.ndarray, masses: np.ndarray, g_const: float, eps: float) -> np.ndarray:
        r12 = positions[1] - positions[0]
        dist2 = float(np.dot(r12, r12) + eps**2)
        inv_dist3 = dist2 ** (-1.5)
        a0 = g_const * masses[1] * r12 * inv_dist3
        a1 = -g_const * masses[0] * r12 * inv_dist3
        return np.vstack([a0, a1])

    def run(self, parameters: dict[str, Any]) -> SimulationData:
        p = {**self.default_parameters(), **parameters}
        self.validate_parameters(p)

        g_const = float(p["G"])
        m1, m2 = float(p["m1"]), float(p["m2"])
        r0, v0 = float(p["r0"]), float(p["v0"])
        dt, duration = float(p["dt"]), float(p["duration"])
        eps = float(p["softening"])

        n_steps = int(np.floor(duration / dt)) + 1
        time = np.linspace(0.0, dt * (n_steps - 1), n_steps, dtype=np.float64)

        masses = np.array([m1, m2], dtype=np.float64)
        positions = np.zeros((n_steps, 2, 2), dtype=np.float64)
        velocities = np.zeros_like(positions)

        positions[0, 0] = np.array([-m2 / (m1 + m2) * r0, 0.0], dtype=np.float64)
        positions[0, 1] = np.array([m1 / (m1 + m2) * r0, 0.0], dtype=np.float64)
        velocities[0, 0] = np.array([0.0, m2 / (m1 + m2) * v0], dtype=np.float64)
        velocities[0, 1] = np.array([0.0, -m1 / (m1 + m2) * v0], dtype=np.float64)

        acc = self._accelerations(positions[0], masses, g_const, eps)
        for i in range(1, n_steps):
            positions[i] = positions[i - 1] + velocities[i - 1] * dt + 0.5 * acc * dt**2
            new_acc = self._accelerations(positions[i], masses, g_const, eps)
            velocities[i] = velocities[i - 1] + 0.5 * (acc + new_acc) * dt
            acc = new_acc

        out = SimulationData(
            time=time,
            positions=positions,
            velocities=velocities,
            masses=masses,
            metadata={
                "dimensions": 2,
                "integrator": "velocity_verlet",
                "G": g_const,
                "softening": eps,
                "units": "dimensionless",
            },
        )
        out.validate()
        return out
