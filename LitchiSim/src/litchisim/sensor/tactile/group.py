"""Composable tactile sensor units and physical-device groups."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping, Sequence, cast

import numpy as np

from ..group import SensorGroup, SensorRelationship, SensorUnit
from ._field import TactileGridConfig
from .layout import (
    TactileFrameEncoder,
    TactileMatrixFrame,
    TactileMatrixLayout,
    TactileReadoutSpec,
    fit_tactile_surface_grid,
)


@dataclass(frozen=True)
class TactileSurfaceGeometry:
    """Body-local geometry used to initialize one tactile sensor unit."""

    vertices_local_m: np.ndarray
    normal_local: np.ndarray

    def __post_init__(self) -> None:
        vertices = np.asarray(self.vertices_local_m, dtype=np.float32)
        normal = np.asarray(self.normal_local, dtype=np.float32).reshape(3)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4:
            raise ValueError("tactile surface vertices must have shape (N>=4, 3)")
        length = float(np.linalg.norm(normal))
        if not np.isfinite(vertices).all() or not np.isfinite(normal).all():
            raise ValueError("tactile surface geometry must be finite")
        if length <= 1.0e-12:
            raise ValueError("tactile surface normal must be nonzero")
        object.__setattr__(self, "vertices_local_m", vertices.copy())
        object.__setattr__(self, "normal_local", (normal / length).copy())


@dataclass(frozen=True, kw_only=True)
class TactileSensorUnit(SensorUnit):
    """One independently parameterized tactile sensor.

    ``grid`` contains the unit's own resolution, physical extent, mounting
    frame, contact response, and signal conversion. ``sensor_type`` describes
    the physical sensing principle without changing the solver adapter. A
    device preset may therefore combine differently configured unit types.
    """

    family: str = field(default="tactile", init=False)
    grid: TactileGridConfig
    surface_name: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.family != "tactile":
            raise ValueError("TactileSensorUnit family must be 'tactile'")

    @property
    def initialization_parameters(self) -> Mapping[str, object]:
        """Parameters for independently constructing this tactile unit."""

        return MappingProxyType(
            {**dict(self.parameters), "grid_config": self.grid}
        )

    @classmethod
    def from_parameters(
        cls,
        name: str,
        *,
        sample_hz: float,
        sensor_type: str = "dense_tactile",
        surface_name: str | None = None,
        **grid_parameters: object,
    ) -> "TactileSensorUnit":
        """Initialize one unit directly from its complete grid parameters."""

        return cls(
            name=name,
            grid=TactileGridConfig(**grid_parameters),
            sample_hz=sample_hz,
            sensor_type=sensor_type,
            surface_name=surface_name,
        )

    def fitted_to(
        self,
        surface: TactileSurfaceGeometry,
        *,
        padding_fraction: float = 0.05,
    ) -> "TactileSensorUnit":
        """Return this unit with its mount and extent fitted to one surface."""

        return replace(
            self,
            grid=fit_tactile_surface_grid(
                surface.vertices_local_m,
                surface.normal_local,
                self.grid,
                padding_fraction=padding_fraction,
            ),
        )


@dataclass(frozen=True)
class TactileDeviceReadout:
    """Relationship between several units and one physical device channel."""

    name: str
    layout: TactileMatrixLayout
    spec: TactileReadoutSpec
    sample_hz: float
    local_taxel_positions_m: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("tactile device readout name must be nonempty")
        if not np.isfinite(self.sample_hz) or not (
            0.0 < self.sample_hz <= self.spec.max_sample_hz
        ):
            raise ValueError(
                "tactile device sample_hz must be positive and within its spec"
            )
        if self.local_taxel_positions_m is not None:
            positions = np.asarray(self.local_taxel_positions_m, dtype=np.float32)
            if positions.shape != (*self.layout.shape, 3):
                raise ValueError(
                    "local taxel positions must match the device layout shape"
                )
            routed = self.layout.valid_mask & (self.layout.surface_index >= 0)
            if not np.isfinite(positions[routed]).all():
                raise ValueError("valid tactile taxel positions must be finite")
            object.__setattr__(self, "local_taxel_positions_m", positions.copy())


class TactileSensorGroup(SensorGroup):
    """An instantiated, structured group of tactile sensor units.

    Preset modules construct this class for real devices. The group owns unit
    relationships and hardware readout encoders, while MPM/SPH/mesh classes
    remain solver adapters that consume :attr:`grid_configs`.
    """

    def __init__(
        self,
        preset_name: str,
        units: Sequence[TactileSensorUnit],
        *,
        readouts: Sequence[TactileDeviceReadout] = (),
        relationships: Sequence[SensorRelationship] = (),
    ) -> None:
        self.readouts = tuple(readouts)
        if any(not isinstance(unit, TactileSensorUnit) for unit in units):
            raise TypeError("TactileSensorGroup accepts only tactile sensor units")
        readout_relationships = tuple(
            SensorRelationship(
                name=f"{readout.name}_routing",
                kind="readout",
                unit_names=readout.layout.surface_names,
            )
            for readout in self.readouts
        )
        super().__init__(
            preset_name,
            units,
            relationships=(*relationships, *readout_relationships),
        )
        readout_names = {readout.name for readout in self.readouts}
        if len(readout_names) != len(self.readouts):
            raise ValueError("tactile device readout names must be unique")
        for readout in self.readouts:
            unknown = set(readout.layout.surface_names) - set(self._units_by_name)
            if unknown:
                raise ValueError(
                    f"readout {readout.name!r} references unknown tactile units: "
                    f"{sorted(unknown)}"
                )
        self._readouts_by_name = {readout.name: readout for readout in self.readouts}
        self._encoders = {
            readout.name: TactileFrameEncoder(
                readout.layout,
                readout.spec,
                sample_hz=readout.sample_hz,
            )
            for readout in self.readouts
        }

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(unit.name for unit in self.units)

    @property
    def grid_configs(self) -> dict[str, TactileGridConfig]:
        """Independent solver-field configuration for every sensor unit."""

        return {unit.name: unit.grid for unit in self.units}

    @property
    def sample_hz(self) -> float:
        """Shared group rate required by a single batched solver adapter."""

        rates = {float(unit.sample_hz) for unit in self.units}
        if len(rates) != 1:
            raise ValueError(
                "this tactile group has multiple unit rates; initialize one "
                "solver adapter/sampling schedule per rate"
            )
        return rates.pop()

    def unit(self, name: str) -> TactileSensorUnit:
        return cast(TactileSensorUnit, super().unit(name))

    def encode_fields(
        self,
        values: Mapping[str, np.ndarray | float] | np.ndarray,
        *,
        timestamp: int,
    ) -> dict[str, TactileMatrixFrame]:
        """Encode unit fields into all hardware-shaped device readouts."""

        if isinstance(values, Mapping):
            by_unit = values
        else:
            fields = np.asarray(values)
            if fields.ndim != 3 or fields.shape[0] != len(self.units):
                raise ValueError(
                    "tactile field array must have shape "
                    f"({len(self.units)}, height, width)"
                )
            by_unit = {
                name: fields[index] for index, name in enumerate(self.names)
            }
        return {
            name: encoder.encode(by_unit, timestamp=timestamp)
            for name, encoder in self._encoders.items()
        }

    @staticmethod
    def _rotation_xyzw(quaternion: np.ndarray) -> np.ndarray:
        values = np.asarray(quaternion, dtype=np.float64).reshape(4)
        norm = float(np.linalg.norm(values))
        if not np.isfinite(norm) or norm <= 1.0e-12:
            raise ValueError("tactile unit quaternion must be finite and nonzero")
        x, y, z, w = values / norm
        return np.asarray(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )

    def world_taxel_positions(
        self,
        readout_name: str,
        unit_poses_xyzw: Mapping[str, tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """Transform every routed taxel from its unit frame to world space."""

        try:
            readout = self._readouts_by_name[readout_name]
        except KeyError as exc:
            raise KeyError(f"unknown tactile device readout {readout_name!r}") from exc
        local = readout.local_taxel_positions_m
        if local is None:
            raise ValueError(
                f"tactile readout {readout_name!r} has no taxel geometry"
            )
        output = np.full_like(local, np.nan)
        for unit_name in readout.layout.surface_names:
            rows, cols = readout.layout.surface_cells(unit_name)
            if not len(rows):
                continue
            try:
                position, quaternion = unit_poses_xyzw[unit_name]
            except KeyError as exc:
                raise KeyError(f"missing pose for tactile unit {unit_name!r}") from exc
            rotation = self._rotation_xyzw(quaternion)
            output[rows, cols] = (
                local[rows, cols] @ rotation.T
                + np.asarray(position, dtype=np.float64)[None, :]
            )
        return output


__all__ = [
    "TactileDeviceReadout",
    "TactileSensorGroup",
    "TactileSensorUnit",
    "TactileSurfaceGeometry",
]
