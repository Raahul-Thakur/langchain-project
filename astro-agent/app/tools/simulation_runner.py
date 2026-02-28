"""Simulation execution tool with validation and observability."""

from __future__ import annotations

import logging
import time
from typing import Any

from app.schemas import SimulationRunMeta
from app.simulations.base import SimulationData
from app.simulations.registry import SimulationRegistry

logger = logging.getLogger(__name__)


class SimulationRunner:
    """Runner that executes registered simulations safely."""

    def __init__(self, registry: SimulationRegistry) -> None:
        self.registry = registry

    def run(self, simulation_name: str, parameters: dict[str, Any]) -> tuple[SimulationRunMeta, SimulationData | None]:
        """Run a simulation and return metadata plus result if successful."""

        start = time.perf_counter()
        try:
            simulation = self.registry.get(simulation_name)
            merged = {**simulation.default_parameters(), **parameters}
            simulation.validate_parameters(merged)
            output = simulation.run(merged)
            output.validate()
            if "units" not in output.metadata:
                output.metadata["units"] = "dimensionless"
                logger.warning("Simulation %s did not declare units; defaulting to dimensionless.", simulation_name)
            runtime = time.perf_counter() - start
            meta = SimulationRunMeta(simulation_name=simulation_name, runtime_seconds=runtime, success=True)
            logger.info("Simulation %s completed in %.4fs", simulation_name, runtime)
            return meta, output
        except Exception as exc:  # noqa: BLE001
            runtime = time.perf_counter() - start
            logger.exception("Simulation %s failed after %.4fs", simulation_name, runtime)
            meta = SimulationRunMeta(
                simulation_name=simulation_name,
                runtime_seconds=runtime,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
            )
            return meta, None
