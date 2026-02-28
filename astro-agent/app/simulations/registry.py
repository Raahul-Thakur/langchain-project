"""Simulation registry with builtin and user-plugin discovery."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from types import ModuleType
from typing import Iterable

from .base import BaseSimulation
from .n_body import NBodySimulation
from .orbital_decay import OrbitalDecaySimulation
from .two_body import TwoBodySimulation

logger = logging.getLogger(__name__)


class SimulationRegistry:
    """Registry and loader for simulation implementations."""

    def __init__(self) -> None:
        self._simulations: dict[str, BaseSimulation] = {}
        self.register_builtin()

    def register(self, simulation: BaseSimulation) -> None:
        """Register a simulation instance by its unique name."""

        self._simulations[simulation.name] = simulation

    def register_builtin(self) -> None:
        """Register built-in simulations."""

        self.register(TwoBodySimulation())
        self.register(NBodySimulation())
        self.register(OrbitalDecaySimulation())

    def names(self) -> list[str]:
        """Return available simulation names."""

        return sorted(self._simulations.keys())

    def get(self, name: str) -> BaseSimulation:
        """Get simulation by name."""

        if name not in self._simulations:
            raise KeyError(f"Unknown simulation '{name}'. Available: {self.names()}")
        return self._simulations[name]

    def load_user_simulations(self, user_dir: str | Path) -> list[str]:
        """Load subclasses of BaseSimulation from Python modules in user_dir."""

        loaded: list[str] = []
        path = Path(user_dir)
        if not path.exists():
            logger.info("User simulation directory %s does not exist; skipping.", path)
            return loaded

        for py_file in path.glob("*.py"):
            if py_file.name.startswith("_"):
                continue
            module = self._import_module(py_file)
            loaded.extend(self._register_from_module(module))
        return loaded

    def _import_module(self, py_file: Path) -> ModuleType:
        module_name = f"user_sim_{py_file.stem}"
        spec = importlib.util.spec_from_file_location(module_name, str(py_file))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load module from {py_file}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _register_from_module(self, module: ModuleType) -> Iterable[str]:
        loaded_names: list[str] = []
        for obj in module.__dict__.values():
            if isinstance(obj, type) and issubclass(obj, BaseSimulation) and obj is not BaseSimulation:
                try:
                    instance = obj()
                    self.register(instance)
                    loaded_names.append(instance.name)
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Failed to load user simulation %s: %s", obj.__name__, exc)
        return loaded_names

