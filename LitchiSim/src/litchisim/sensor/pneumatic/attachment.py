"""Pressure-limited attachment derived from a pneumatic chamber reading."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

from ..base import SensorBase, SensorSpec
from . import PneumaticChamber, PneumaticPressureSensor


@dataclass(frozen=True, slots=True)
class PressureAttachmentParameters:
    ambient_pressure_pa: float
    attached_pressure_pa: float
    chamber_volume_m3: float
    effective_area_m2: float
    tangential_coefficient: float

    @classmethod
    def from_mapping(
        cls, values: Mapping[str, Any]
    ) -> "PressureAttachmentParameters":
        ambient = float(
            values.get("ambient_pressure_pa", values.get("atmospheric_pressure_pa"))
        )
        attached = float(
            values.get("attached_pressure_pa", values.get("sealed_cavity_pressure_pa"))
        )
        if "effective_area_m2" in values:
            area = float(values["effective_area_m2"])
        else:
            diameter = float(values["cup_diameter_m"])
            area = math.pi * (0.5 * diameter) ** 2
        if "chamber_volume_m3" in values:
            volume = float(values["chamber_volume_m3"])
        else:
            depth = float(values.get("cavity_depth_m", 0.006))
            volume = area * depth
        coefficient = float(
            values.get(
                "tangential_coefficient", values.get("friction_coefficient", 0.0)
            )
        )
        result = cls(
            ambient_pressure_pa=ambient,
            attached_pressure_pa=attached,
            chamber_volume_m3=volume,
            effective_area_m2=area,
            tangential_coefficient=coefficient,
        )
        result.validate()
        return result

    def validate(self) -> None:
        values = (
            self.ambient_pressure_pa,
            self.attached_pressure_pa,
            self.chamber_volume_m3,
            self.effective_area_m2,
            self.tangential_coefficient,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("pressure attachment parameters must be finite")
        if self.ambient_pressure_pa <= 0.0:
            raise ValueError("ambient pressure must be positive")
        if not 0.0 < self.attached_pressure_pa < self.ambient_pressure_pa:
            raise ValueError("attached pressure must be positive and below ambient")
        if self.chamber_volume_m3 <= 0.0 or self.effective_area_m2 <= 0.0:
            raise ValueError("chamber volume and effective area must be positive")
        if self.tangential_coefficient < 0.0:
            raise ValueError("tangential coefficient must be non-negative")

    @property
    def atmospheric_pressure_pa(self) -> float:
        return self.ambient_pressure_pa

    @property
    def sealed_cavity_pressure_pa(self) -> float:
        return self.attached_pressure_pa

    @property
    def friction_coefficient(self) -> float:
        return self.tangential_coefficient

    @property
    def cup_diameter_m(self) -> float:
        return 2.0 * math.sqrt(self.effective_area_m2 / math.pi)


@dataclass(frozen=True, slots=True)
class PressureAttachmentReading:
    sealed: bool
    cavity_pressure_pa: float
    pressure_delta_pa: float
    normal_force_n: float
    tangential_capacity_n: float


class PressureAttachmentSensor(SensorBase):
    """Pressure sensor plus capacity estimate for a sealed attachment."""

    def __init__(self, parameters: PressureAttachmentParameters) -> None:
        parameters.validate()
        self.parameters = parameters
        self.chamber = PneumaticChamber(
            volume_m3=parameters.chamber_volume_m3,
            ambient_pressure_pa=parameters.ambient_pressure_pa,
        )
        self.pressure_sensor = PneumaticPressureSensor(self.chamber)
        self._sealed = False

    @property
    def spec(self) -> SensorSpec:
        return SensorSpec(
            sensor_type="pneumatic_pressure_attachment",
            adapter="sealed_lumped_chamber_capacity",
            input_fields=(
                "seal_state",
                "gas_amount_mol",
                "temperature_K",
                "volume_m3",
                "effective_area_m2",
            ),
            output_fields=(
                "cavity_pressure_Pa",
                "pressure_delta_Pa",
                "normal_force_N",
                "tangential_capacity_N",
            ),
            differentiable=False,
        )

    @property
    def sealed(self) -> bool:
        return self._sealed

    def establish(self) -> PressureAttachmentReading:
        self._sealed = True
        self.chamber.set_pressure(self.parameters.attached_pressure_pa)
        return self.reading()

    def release(self) -> PressureAttachmentReading:
        self._sealed = False
        self.chamber.set_pressure(self.parameters.ambient_pressure_pa)
        return self.reading()

    def update(self) -> PressureAttachmentReading:
        return self.reading()

    def reading(self) -> PressureAttachmentReading:
        pressure = self.pressure_sensor.update()
        delta = max(0.0, -pressure.gauge_pressure_pa) if self._sealed else 0.0
        normal = delta * self.parameters.effective_area_m2
        return PressureAttachmentReading(
            sealed=self._sealed,
            cavity_pressure_pa=pressure.absolute_pressure_pa,
            pressure_delta_pa=delta,
            normal_force_n=normal,
            tangential_capacity_n=self.parameters.tangential_coefficient * normal,
        )


__all__ = [
    "PressureAttachmentParameters",
    "PressureAttachmentReading",
    "PressureAttachmentSensor",
]
