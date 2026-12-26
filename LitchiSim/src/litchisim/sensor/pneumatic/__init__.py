"""Pneumatic chamber dynamics, pressure sensing, and surface coupling."""

from __future__ import annotations
from abc import abstractmethod
from dataclasses import dataclass
from litchisim.engine.backend.custom.pneumatic import (
    IDEAL_GAS_CONSTANT_J_MOL_K,
    IsotropicMembraneCompliance,
    PneumaticChamber,
)
from ..base import SensorBase, SensorSpec


@dataclass(frozen=True, slots=True)
class PneumaticReading:
    """One lumped gas-pressure observation in SI units."""

    absolute_pressure_pa: float
    gauge_pressure_pa: float
    volume_m3: float
    gas_amount_mol: float
    temperature_k: float


class PneumaticSensorBase(SensorBase):
    """Base class for sensors observing a lumped pneumatic chamber."""

    @abstractmethod
    def update(self) -> PneumaticReading:
        """Sample the current chamber state."""


class PneumaticPressureSensor(PneumaticSensorBase):
    """Observe absolute and signed gauge pressure from a pneumatic chamber."""

    def __init__(self, chamber: PneumaticChamber) -> None:
        if not isinstance(chamber, PneumaticChamber):
            raise TypeError("pneumatic pressure sensor requires a PneumaticChamber")
        self.chamber = chamber

    @property
    def spec(self) -> SensorSpec:
        return SensorSpec(
            sensor_type="pneumatic_pressure",
            adapter="lumped_ideal_gas_chamber",
            input_fields=("gas_amount_mol", "temperature_K", "volume_m3"),
            output_fields=(
                "absolute_pressure_Pa",
                "gauge_pressure_Pa",
                "volume_m3",
                "gas_amount_mol",
                "temperature_K",
            ),
            differentiable=False,
        )

    def update(self) -> PneumaticReading:
        pressure = self.chamber.pressure_pa
        return PneumaticReading(
            absolute_pressure_pa=pressure,
            gauge_pressure_pa=pressure - self.chamber.ambient_pressure_pa,
            volume_m3=self.chamber.volume_m3,
            gas_amount_mol=self.chamber.gas_amount_mol,
            temperature_k=self.chamber.temperature_k,
        )


from .attachment import (
    PressureAttachmentParameters,
    PressureAttachmentReading,
    PressureAttachmentSensor,
)
from .surface import (
    pressure_vertex_forces,
    signed_surface_volume_m3,
    surface_volume_m3,
)

__all__ = [
    "IDEAL_GAS_CONSTANT_J_MOL_K",
    "IsotropicMembraneCompliance",
    "PneumaticChamber",
    "PneumaticPressureSensor",
    "PneumaticReading",
    "PneumaticSensorBase",
    "PressureAttachmentParameters",
    "PressureAttachmentReading",
    "PressureAttachmentSensor",
    "pressure_vertex_forces",
    "signed_surface_volume_m3",
    "surface_volume_m3",
]
