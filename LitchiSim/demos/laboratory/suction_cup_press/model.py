"""Compatibility names for the shared pneumatic attachment sensor."""

from litchisim.sensor.pneumatic import (
    PressureAttachmentParameters as SuctionParameters,
    PressureAttachmentReading as SuctionReading,
    PressureAttachmentSensor as SuctionSealModel,
)


__all__ = ["SuctionParameters", "SuctionReading", "SuctionSealModel"]
