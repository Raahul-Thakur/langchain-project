"""Numerically stable diagnostics for simulation outputs."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.schemas import AnalysisResult, EnergyMetrics, OrbitalMetrics, StabilityMetrics
from app.simulations.base import SimulationData


class SimulationAnalyzer:
    """Compute energy, orbital, and stability diagnostics."""

    def __init__(self, g_const: float = 1.0) -> None:
        self.g_const = g_const

    def _energy_timeseries(self, data: SimulationData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        masses = data.masses
        v2 = np.sum(data.velocities**2, axis=2)
        kinetic = 0.5 * np.sum(masses[None, :] * v2, axis=1)

        t_steps, n_particles, _ = data.positions.shape
        potential = np.zeros(t_steps, dtype=np.float64)
        eps = float(data.metadata.get("softening", 0.0))
        g_used = float(data.metadata.get("G", self.g_const))
        for i in range(n_particles):
            for j in range(i + 1, n_particles):
                r = np.linalg.norm(data.positions[:, i] - data.positions[:, j], axis=1)
                potential -= g_used * masses[i] * masses[j] / np.sqrt(r**2 + eps**2)

        total = kinetic + potential
        return kinetic, potential, total

    def _orbital_metrics(self, data: SimulationData) -> OrbitalMetrics:
        if data.positions.shape[1] < 2:
            return OrbitalMetrics()
        rel_r = data.positions[:, 1] - data.positions[:, 0]
        rel_v = data.velocities[:, 1] - data.velocities[:, 0]
        m1, m2 = float(data.masses[0]), float(data.masses[1])
        mu = float(data.metadata.get("G", self.g_const)) * (m1 + m2)

        r = np.linalg.norm(rel_r, axis=1)
        v = np.linalg.norm(rel_v, axis=1)
        spec_energy = 0.5 * v**2 - mu / np.maximum(r, 1e-12)
        e_vec = np.column_stack([
            rel_v[:, 1] * (rel_r[:, 0] * rel_v[:, 1] - rel_r[:, 1] * rel_v[:, 0]) / mu - rel_r[:, 0] / np.maximum(r, 1e-12),
            -rel_v[:, 0] * (rel_r[:, 0] * rel_v[:, 1] - rel_r[:, 1] * rel_v[:, 0]) / mu - rel_r[:, 1] / np.maximum(r, 1e-12),
        ])
        ecc = float(np.median(np.linalg.norm(e_vec, axis=1)))

        median_energy = float(np.median(spec_energy))
        if median_energy < 0:
            a = -mu / (2 * median_energy)
            period = 2 * np.pi * np.sqrt(a**3 / mu)
            return OrbitalMetrics(semi_major_axis=float(a), eccentricity=ecc, period_estimate=float(period))
        return OrbitalMetrics(semi_major_axis=None, eccentricity=ecc, period_estimate=None)

    def _stability_metrics(self, data: SimulationData) -> StabilityMetrics:
        pos = data.positions
        n = pos.shape[1]
        pair_distances: list[np.ndarray] = []
        for i in range(n):
            for j in range(i + 1, n):
                pair_distances.append(np.linalg.norm(pos[:, i] - pos[:, j], axis=1))
        if not pair_distances:
            d = np.linalg.norm(pos[:, 0], axis=1)
            pair = d[None, :]
        else:
            pair = np.array(pair_distances)
        mean_dist = float(np.mean(pair))
        cv = float(np.std(pair) / (mean_dist + 1e-12))
        max_radius = float(np.max(np.linalg.norm(pos, axis=2)))
        is_stable = bool(cv < 1.0 and np.isfinite(max_radius))
        return StabilityMetrics(
            mean_pairwise_distance=mean_dist,
            distance_cv=cv,
            max_radius=max_radius,
            is_stable=is_stable,
        )

    def analyze(self, data: SimulationData) -> AnalysisResult:
        """Compute all required diagnostics as structured output."""

        kinetic, potential, total = self._energy_timeseries(data)
        e0 = float(total[0])
        rel = np.abs((total - e0) / (np.abs(e0) + 1e-12))
        energy = EnergyMetrics(
            initial_total_energy=e0,
            final_total_energy=float(total[-1]),
            relative_drift=float(rel[-1]),
            rms_drift=float(np.sqrt(np.mean(rel**2))),
        )

        orbital = self._orbital_metrics(data)
        stability = self._stability_metrics(data)

        summary_stats: dict[str, Any] = {
            "timesteps": float(data.time.size),
            "particles": float(data.positions.shape[1]),
            "dimensions": float(data.positions.shape[2]),
            "mean_speed": float(np.mean(np.linalg.norm(data.velocities, axis=2))),
            "max_speed": float(np.max(np.linalg.norm(data.velocities, axis=2))),
            "mean_kinetic_energy": float(np.mean(kinetic)),
            "mean_potential_energy": float(np.mean(potential)),
        }
        return AnalysisResult(energy=energy, orbital=orbital, stability=stability, summary_stats=summary_stats)

