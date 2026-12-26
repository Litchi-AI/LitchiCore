"""Common thermal sensor interface."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

from ..base import SensorBase


@dataclass(frozen=True)
class ThermalSensorInput:
    positions: Any
    dt: float
    heat_rate: Any | None = None


class ThermalSensorBase(SensorBase):
    @abstractmethod
    def step(self, positions, dt: float, *, heat_rate=None):
        """Advance one runtime thermal observation."""

    def sample(self, sample: ThermalSensorInput):
        return self.step(
            sample.positions,
            sample.dt,
            heat_rate=sample.heat_rate,
        )


__all__ = ["ThermalSensorBase", "ThermalSensorInput"]
