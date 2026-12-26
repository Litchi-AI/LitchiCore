"""Sensor-unit descriptors and structured physical-device groups."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Callable, Mapping, Sequence, TypeVar

import numpy as np


_SensorT = TypeVar("_SensorT")


def _immutable_mapping(values: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(dict(values))


@dataclass(frozen=True, kw_only=True)
class SensorUnit:
    """One independently configured sensor in a physical device.

    ``parameters`` contains only constructor parameters owned by this unit.
    Runtime dependencies such as a simulation model or solver are supplied to
    :meth:`initialize`, keeping reusable device presets independent of a scene.
    Sensor-family-specific descriptors may subclass this class and extend
    :attr:`initialization_parameters` with typed configuration objects.
    """

    name: str
    family: str
    sensor_type: str
    sample_hz: float
    mount_name: str | None = None
    parameters: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for label, value in (
            ("name", self.name),
            ("family", self.family),
            ("sensor_type", self.sensor_type),
        ):
            if not value or not value.strip():
                raise ValueError(f"sensor unit {label} must be nonempty")
        if not np.isfinite(self.sample_hz) or self.sample_hz <= 0.0:
            raise ValueError("sensor unit sample_hz must be positive and finite")
        if self.mount_name is not None and not self.mount_name.strip():
            raise ValueError("sensor unit mount_name must be nonempty when set")
        object.__setattr__(self, "parameters", _immutable_mapping(self.parameters))

    @property
    def initialization_parameters(self) -> Mapping[str, object]:
        """Constructor parameters specific to this unit."""

        return self.parameters

    def initialize(
        self,
        constructor: Callable[..., _SensorT],
        /,
        *args: object,
        **overrides: object,
    ) -> _SensorT:
        """Instantiate this unit with scene dependencies and optional overrides."""

        parameters = dict(self.initialization_parameters)
        parameters.update(overrides)
        return constructor(*args, **parameters)


@dataclass(frozen=True, kw_only=True)
class SensorRelationship:
    """A named structural relationship among units in one device preset."""

    name: str
    unit_names: tuple[str, ...]
    kind: str = "assembly"
    parameters: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("sensor relationship name must be nonempty")
        if not self.kind or not self.kind.strip():
            raise ValueError("sensor relationship kind must be nonempty")
        names = tuple(str(name) for name in self.unit_names)
        if not names or any(not name.strip() for name in names):
            raise ValueError("sensor relationship requires nonempty unit names")
        if len(set(names)) != len(names):
            raise ValueError("sensor relationship unit names must be unique")
        object.__setattr__(self, "unit_names", names)
        object.__setattr__(self, "parameters", _immutable_mapping(self.parameters))


class SensorGroup:
    """A heterogeneous group matching the sensor topology of a real device."""

    def __init__(
        self,
        preset_name: str,
        units: Sequence[SensorUnit],
        *,
        relationships: Sequence[SensorRelationship] = (),
    ) -> None:
        if not preset_name or not preset_name.strip():
            raise ValueError("sensor group preset name must be nonempty")
        self.preset_name = preset_name
        self.units = tuple(units)
        self.relationships = tuple(relationships)
        if not self.units:
            raise ValueError("sensor group requires at least one unit")

        self._units_by_name = {unit.name: unit for unit in self.units}
        if len(self._units_by_name) != len(self.units):
            raise ValueError("sensor unit names must be unique within a group")
        self._relationships_by_name = {
            relationship.name: relationship for relationship in self.relationships
        }
        if len(self._relationships_by_name) != len(self.relationships):
            raise ValueError("sensor relationship names must be unique")
        known_names = set(self._units_by_name)
        for relationship in self.relationships:
            unknown = set(relationship.unit_names) - known_names
            if unknown:
                raise ValueError(
                    f"relationship {relationship.name!r} references unknown "
                    f"sensor units: {sorted(unknown)}"
                )

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(unit.name for unit in self.units)

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(unit.family for unit in self.units))

    @property
    def sample_rates_hz(self) -> tuple[float, ...]:
        return tuple(sorted({float(unit.sample_hz) for unit in self.units}))

    def unit(self, name: str) -> SensorUnit:
        try:
            return self._units_by_name[name]
        except KeyError as exc:
            raise KeyError(f"unknown sensor unit {name!r}") from exc

    def relationship(self, name: str) -> SensorRelationship:
        try:
            return self._relationships_by_name[name]
        except KeyError as exc:
            raise KeyError(f"unknown sensor relationship {name!r}") from exc

    def units_for_family(self, family: str) -> tuple[SensorUnit, ...]:
        """Return all units in one sensor family, preserving preset order."""

        return tuple(unit for unit in self.units if unit.family == family)

    def units_for_type(self, sensor_type: str) -> tuple[SensorUnit, ...]:
        """Return all units using one sensing principle or implementation type."""

        return tuple(unit for unit in self.units if unit.sensor_type == sensor_type)


__all__ = [
    "SensorGroup",
    "SensorRelationship",
    "SensorUnit",
]
