"""Small N-body simulation with leapfrog integration."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseSimulation, SimulationData


class NBodySimulation(BaseSimulation):
    """Mini N-body simulation intended for explainable demos."""

    name = "n_body_mini"
    description = "N-body gravitating particles integrated with kick-drift-kick leapfrog."

    def default_parameters(self) -> dict[str, Any]:
        return {
            "G": 1.0,
            "n_particles": 6,
            "mass_scale": 1.0,
            "radius_scale": 2.0,
            "velocity_scale": 0.5,
            "dt": 0.003,
            "duration": 6.0,
            "softening": 1e-2,
            "seed": 42,
        }

    def validate_parameters(self, parameters: dict[str, Any]) -> None:
        if int(parameters["n_particles"]) < 3:
            raise ValueError("n_particles must be >= 3.")
        for key in ("mass_scale", "radius_scale", "velocity_scale", "dt", "duration"):
            if float(parameters[key]) <= 0:
                raise ValueError(f"{key} must be positive.")

    def _accelerations(self, positions: np.ndarray, masses: np.ndarray, g_const: float, eps: float) -> np.ndarray:
        n = positions.shape[0]
        acc = np.zeros_like(positions)
        for i in range(n):
            diff = positions - positions[i]
            dist2 = np.sum(diff**2, axis=1) + eps**2
            inv_dist3 = np.where(np.arange(n) == i, 0.0, dist2 ** (-1.5))
            acc[i] = g_const * np.sum((masses[:, None] * inv_dist3[:, None]) * diff, axis=0)
        return acc

    def run(self, parameters: dict[str, Any]) -> SimulationData:
        p = {**self.default_parameters(), **parameters}
        self.validate_parameters(p)

        g_const = float(p["G"])
        n = int(p["n_particles"])
        mass_scale = float(p["mass_scale"])
        radius_scale = float(p["radius_scale"])
        velocity_scale = float(p["velocity_scale"])
        dt = float(p["dt"])
        duration = float(p["duration"])
        eps = float(p["softening"])
        seed = int(p["seed"])

        rng = np.random.default_rng(seed)
        masses = mass_scale * (0.5 + rng.random(n))
        theta = rng.uniform(0, 2 * np.pi, n)
        radius = radius_scale * np.sqrt(rng.random(n))
        positions0 = np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])
        tangential = np.column_stack([-np.sin(theta), np.cos(theta)])
        velocities0 = velocity_scale * tangential + 0.05 * rng.normal(size=(n, 2))

        n_steps = int(np.floor(duration / dt)) + 1
        time = np.linspace(0.0, dt * (n_steps - 1), n_steps, dtype=np.float64)
        positions = np.zeros((n_steps, n, 2), dtype=np.float64)
        velocities = np.zeros_like(positions)
        positions[0], velocities[0] = positions0, velocities0

        acc = self._accelerations(positions[0], masses, g_const, eps)
        v_half = velocities[0] + 0.5 * dt * acc
        for i in range(1, n_steps):
            positions[i] = positions[i - 1] + dt * v_half
            new_acc = self._accelerations(positions[i], masses, g_const, eps)
            v_half = v_half + dt * new_acc
            velocities[i] = v_half - 0.5 * dt * new_acc

        out = SimulationData(
            time=time,
            positions=positions,
            velocities=velocities,
            masses=masses.astype(np.float64),
            metadata={
                "dimensions": 2,
                "integrator": "leapfrog_kdk",
                "G": g_const,
                "softening": eps,
                "seed": seed,
                "units": "dimensionless",
            },
        )
        out.validate()
        return out
