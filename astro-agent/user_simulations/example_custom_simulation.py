"""Example custom simulation plugin."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.simulations.base import BaseSimulation, SimulationData


class CircularOrbitDemo(BaseSimulation):
    """Demonstration custom simulation users can replace with their own models."""

    name = "custom_circular_orbit"
    description = "Simple scripted circular motion example for plugin integration."

    def default_parameters(self) -> dict[str, Any]:
        return {"radius": 1.5, "omega": 1.2, "dt": 0.01, "duration": 2.0}

    def validate_parameters(self, parameters: dict[str, Any]) -> None:
        if float(parameters["radius"]) <= 0:
            raise ValueError("radius must be positive.")
        if float(parameters["dt"]) <= 0:
            raise ValueError("dt must be positive.")
        if float(parameters["duration"]) <= 0:
            raise ValueError("duration must be positive.")

    def run(self, parameters: dict[str, Any]) -> SimulationData:
        p = {**self.default_parameters(), **parameters}
        self.validate_parameters(p)
        radius = float(p["radius"])
        omega = float(p["omega"])
        dt = float(p["dt"])
        duration = float(p["duration"])

        n_steps = int(np.floor(duration / dt)) + 1
        t = np.linspace(0.0, dt * (n_steps - 1), n_steps, dtype=np.float64)

        pos = np.zeros((n_steps, 1, 2), dtype=np.float64)
        vel = np.zeros((n_steps, 1, 2), dtype=np.float64)
        pos[:, 0, 0] = radius * np.cos(omega * t)
        pos[:, 0, 1] = radius * np.sin(omega * t)
        vel[:, 0, 0] = -radius * omega * np.sin(omega * t)
        vel[:, 0, 1] = radius * omega * np.cos(omega * t)

        out = SimulationData(
            time=t,
            positions=pos,
            velocities=vel,
            masses=np.array([1.0], dtype=np.float64),
            metadata={"dimensions": 2, "integrator": "analytic", "G": 1.0, "softening": 0.0, "units": "dimensionless"},
        )
        out.validate()
        return out
