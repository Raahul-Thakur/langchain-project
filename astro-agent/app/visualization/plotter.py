"""Plot generation for simulation diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from app.analysis.metrics import SimulationAnalyzer
from app.simulations.base import SimulationData


class SimulationPlotter:
    """Create publication-quality figures for simulation outputs."""

    def __init__(self, output_dir: str | Path = "reports/figures") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update(
            {
                "figure.dpi": 160,
                "axes.grid": True,
                "font.size": 11,
                "axes.titlesize": 13,
                "axes.labelsize": 11,
                "legend.fontsize": 9,
            }
        )

    def _save(self, fig: plt.Figure, filename: str) -> str:
        path = self.output_dir / filename
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def trajectory_plot(self, data: SimulationData, prefix: str) -> str:
        """Plot particle trajectories in Cartesian coordinates."""

        fig, ax = plt.subplots(figsize=(7, 5))
        for i in range(data.positions.shape[1]):
            ax.plot(data.positions[:, i, 0], data.positions[:, i, 1], label=f"Particle {i}")
            ax.scatter(data.positions[0, i, 0], data.positions[0, i, 1], marker="o", s=20)
        ax.set_title("Trajectory Plot")
        ax.set_xlabel("x [arb. units]")
        ax.set_ylabel("y [arb. units]")
        ax.legend(loc="best")
        return self._save(fig, f"{prefix}_trajectory.png")

    def energy_vs_time(self, data: SimulationData, prefix: str) -> str:
        """Plot kinetic, potential, and total energy vs time."""

        analyzer = SimulationAnalyzer()
        kinetic, potential, total = analyzer._energy_timeseries(data)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(data.time, kinetic, label="Kinetic")
        ax.plot(data.time, potential, label="Potential")
        ax.plot(data.time, total, label="Total", linewidth=2)
        ax.set_title("Energy vs Time")
        ax.set_xlabel("Time [arb. units]")
        ax.set_ylabel("Energy [arb. units]")
        ax.legend(loc="best")
        return self._save(fig, f"{prefix}_energy.png")

    def phase_space(self, data: SimulationData, prefix: str, particle_index: int = 1) -> str:
        """Plot x-vx phase-space projection for a selected particle."""

        idx = min(max(0, particle_index), data.positions.shape[1] - 1)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(data.positions[:, idx, 0], data.velocities[:, idx, 0], color="tab:red")
        ax.set_title(f"Phase Space (Particle {idx})")
        ax.set_xlabel("x [arb. units]")
        ax.set_ylabel("vx [arb. units]")
        return self._save(fig, f"{prefix}_phase_space.png")

    def distance_vs_time(self, data: SimulationData, prefix: str, i: int = 0, j: int = 1) -> str:
        """Plot pairwise distance for particles i and j."""

        i = min(max(0, i), data.positions.shape[1] - 1)
        j = min(max(0, j), data.positions.shape[1] - 1)
        dist = np.linalg.norm(data.positions[:, i] - data.positions[:, j], axis=1)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(data.time, dist, color="tab:green")
        ax.set_title(f"Distance vs Time (Particle {i}-{j})")
        ax.set_xlabel("Time [arb. units]")
        ax.set_ylabel("Distance [arb. units]")
        return self._save(fig, f"{prefix}_distance.png")

    def trajectory_3d_projection(self, data: SimulationData, prefix: str) -> str:
        """Optional pseudo-3D trajectory projection for 2D simulations."""

        z = np.zeros_like(data.positions[:, :, 0])
        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection="3d")
        for i in range(data.positions.shape[1]):
            ax.plot(data.positions[:, i, 0], data.positions[:, i, 1], z[:, i], label=f"Particle {i}")
        ax.set_title("3D Trajectory Projection")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        return self._save(fig, f"{prefix}_trajectory_3d.png")

