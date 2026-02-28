"""Base simulation abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(slots=True)
class SimulationData:
    """Standardized particle/time-series simulation output."""

    time: FloatArray
    positions: FloatArray
    velocities: FloatArray
    masses: FloatArray
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate array shapes and consistency."""

        if self.time.ndim != 1:
            raise ValueError("time must be a 1D array.")
        if self.positions.ndim != 3:
            raise ValueError("positions must have shape (T, N, D).")
        if self.velocities.ndim != 3:
            raise ValueError("velocities must have shape (T, N, D).")
        if self.positions.shape != self.velocities.shape:
            raise ValueError("positions and velocities must share the same shape.")
        if self.positions.shape[0] != self.time.shape[0]:
            raise ValueError("T in positions/velocities must match len(time).")
        if self.masses.ndim != 1:
            raise ValueError("masses must be a 1D array.")
        if self.positions.shape[1] != self.masses.shape[0]:
            raise ValueError("N in positions must match len(masses).")

    def to_serializable(self) -> dict[str, Any]:
        """Convert output to JSON-serializable structures."""

        return {
            "time": self.time.tolist(),
            "positions": self.positions.tolist(),
            "velocities": self.velocities.tolist(),
            "masses": self.masses.tolist(),
            "metadata": self.metadata,
        }


class BaseSimulation(ABC):
    """Abstract base class for user-pluggable simulations."""

    name: str
    description: str

    @abstractmethod
    def default_parameters(self) -> dict[str, Any]:
        """Return default simulation parameters."""

    @abstractmethod
    def validate_parameters(self, parameters: dict[str, Any]) -> None:
        """Validate run parameters."""

    @abstractmethod
    def run(self, parameters: dict[str, Any]) -> SimulationData:
        """Execute the simulation and return standardized output."""

