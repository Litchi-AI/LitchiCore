"""Solver-independent tactile sensor contracts.

Solver adapters consume their native contact representation, but every tactile
sensor exposes the same metadata and reading types at the package boundary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..base import SensorBase, SensorSpec
from ._field import (
    TactileFieldDeviceReading,
    TactileFieldReading,
    TactileGridConfig,
    TactileObservationParameters,
    TactileReading,
)


TactileSolverKind = Literal["mpm", "sph", "mesh"]


@dataclass(frozen=True)
class TactileSensorInput:
    """Normalized input envelope accepted by every tactile adapter.

    ``state`` is the solver state containing body transforms. ``contacts`` is
    optional for solvers such as MPM whose wrapper exposes contact collection
    directly, and required for explicit mesh/rigid contact solvers.
    """

    state: Any
    dt: float
    contacts: Any | None = None
    solver: Any | None = None
    observables: Any | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("tactile sample dt must be positive and finite")


@dataclass(frozen=True)
class TactileSensorSpec(SensorSpec):
    """Stable metadata describing one solver-specific tactile adapter."""

    solver_kind: TactileSolverKind
    sensor_names: tuple[str, ...]
    coordinate_frame: str = "sensor"
    supports_dense_field: bool = True
    supports_window_accumulation: bool = False


class TactileSensorBase(SensorBase, ABC):
    """Common public interface for tactile sensors across solver families."""

    solver_kind: TactileSolverKind
    names: tuple[str, ...]
    grid_config: TactileGridConfig | None
    grid_configs: tuple[TactileGridConfig, ...] | None

    @property
    def spec(self) -> TactileSensorSpec:
        if self.solver_kind in {"mpm", "sph"}:
            adapter = "particle_boundary_impulse"
        else:
            adapter = "explicit_mesh_contact_force"

        return TactileSensorSpec(
            sensor_type="tactile",
            adapter=adapter,
            input_fields=self.input_fields,
            output_fields=(
                "total_force_N",
                "contact_count",
                "force_grid_N",
                "normal_force_N",
                "shear_force_N",
                "pressure_Pa",
                "contact_depth_m",
                "shear_displacement_m",
                "marker_displacement_m",
                "contact_signal",
                "raw_signal",
                "points_grid_m",
            ),
            differentiable=True,
            solver_kind=self.solver_kind,
            sensor_names=tuple(self.names),
            supports_dense_field=self.has_field,
            supports_window_accumulation=self.supports_window_accumulation,
        )

    @property
    @abstractmethod
    def input_fields(self) -> tuple[str, ...]:
        """Native fields required from the selected solver adapter."""

    @property
    def supports_window_accumulation(self) -> bool:
        return False

    @property
    @abstractmethod
    def has_field(self) -> bool:
        """Whether the sensor exposes dense taxel observations."""

    @abstractmethod
    def update_sample(self, sample: TactileSensorInput) -> None:
        """Consume one normalized solver sample."""

    @abstractmethod
    def field_device_reading(self) -> TactileFieldDeviceReading:
        """Return the reusable device-resident dense field."""

    @abstractmethod
    def make_observation_parameters(
        self,
        *,
        requires_grad: bool = False,
    ) -> TactileObservationParameters:
        """Create independent continuous parameters for Tape evaluation."""

    @abstractmethod
    def field_reading(self) -> TactileFieldReading:
        """Return the common host-side dense field."""

    @abstractmethod
    def field_torch_reading(self) -> dict[str, Any]:
        """Return zero-copy channel-first tensor views for RL observations."""

    @abstractmethod
    def reading(self, *, include_field: bool = False) -> TactileReading:
        """Return the common aggregate reading and optional dense field."""

    def sample(
        self,
        sample: TactileSensorInput,
        *,
        include_field: bool = False,
    ) -> TactileReading:
        """Solver-independent one-call sampling interface."""

        self.update_sample(sample)
        return self.reading(include_field=include_field)


__all__ = [
    "TactileFieldDeviceReading",
    "TactileFieldReading",
    "TactileGridConfig",
    "TactileObservationParameters",
    "TactileReading",
    "TactileSensorBase",
    "TactileSensorInput",
    "TactileSensorSpec",
    "TactileSolverKind",
]
