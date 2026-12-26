"""Wuji Hand v1 physical-device sensor-group preset."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

from ..group import SensorRelationship
from ..tactile._field import TactileGridConfig
from ..tactile.group import (
    TactileDeviceReadout,
    TactileSensorGroup,
    TactileSensorUnit,
    TactileSurfaceGeometry,
)
from ..tactile.layout import (
    TactileFrameEncoder,
    TactileMatrixLayout,
    TactileReadoutSpec,
)


WUJI_TACTILE_ROWS = 24
WUJI_TACTILE_COLS = 32
WUJI_TACTILE_MAX_PRESSURE_PA = 400_000.0
WUJI_TACTILE_MAX_SAMPLE_HZ = 120.0
WUJI_TACTILE_ZONES = (
    "palm",
    "thumb_proximal",
    "thumb_middle",
    "thumb_distal",
    "index_proximal",
    "index_middle",
    "index_distal",
    "middle_proximal",
    "middle_middle",
    "middle_distal",
    "ring_proximal",
    "ring_middle",
    "ring_distal",
    "pinky_proximal",
    "pinky_middle",
    "pinky_distal",
)

WUJI_HAND_V1_READOUT = TactileReadoutSpec(
    name="wuji_hand_v1_tactile_glove",
    channel="pressure",
    minimum=0.0,
    maximum=WUJI_TACTILE_MAX_PRESSURE_PA,
    max_sample_hz=WUJI_TACTILE_MAX_SAMPLE_HZ,
    normalize=True,
    invalid_value=np.nan,
    sequence_modulus=1 << 16,
    timestamp_modulus=1 << 32,
)


class WujiHandTactileLayout(TactileMatrixLayout):
    """Nominal 24x32 routing over sixteen moving Wuji glove regions."""

    @classmethod
    def nominal_simulation(
        cls,
        surface_names: Sequence[str] = WUJI_TACTILE_ZONES,
    ) -> "WujiHandTactileLayout":
        names = tuple(str(name) for name in surface_names)
        if len(names) != len(WUJI_TACTILE_ZONES):
            raise ValueError("Wuji tactile layout requires sixteen surfaces")
        routing = np.full(
            (WUJI_TACTILE_ROWS, WUJI_TACTILE_COLS), -1, dtype=np.int16
        )
        columns = ((0, 5), (6, 11), (12, 17), (18, 23), (24, 29))
        fingers = ("thumb", "index", "middle", "ring", "pinky")
        row_regions = ((8, 12, "proximal"), (4, 8, "middle"), (0, 4, "distal"))
        for finger, (col0, col1) in zip(fingers, columns, strict=True):
            for row0, row1, segment in row_regions:
                zone_index = WUJI_TACTILE_ZONES.index(f"{finger}_{segment}")
                routing[row0:row1, col0:col1] = zone_index
        routing[12:24, 3:29] = WUJI_TACTILE_ZONES.index("palm")
        return cls(names, routing)

    @property
    def zone_index(self) -> np.ndarray:
        """Compatibility alias for existing Wuji callers."""

        return self.surface_index

    def zone_cells(self, zone: str) -> tuple[np.ndarray, np.ndarray]:
        return self.surface_cells(zone)


def create_wuji_hand_v1_sensor_group(
    unit_names: Sequence[str],
    template: TactileGridConfig,
    *,
    surfaces: Mapping[str, TactileSurfaceGeometry],
    sample_hz: float,
    hardware_valid_mask: np.ndarray | None = None,
    unit_overrides: Mapping[str, Mapping[str, object]] | None = None,
) -> TactileSensorGroup:
    """Create the dual Wuji device group and its two hardware readouts."""

    expected = tuple(
        f"{side}_wuji_{zone}_patch"
        for side in ("left", "right")
        for zone in WUJI_TACTILE_ZONES
    )
    names = tuple(str(name) for name in unit_names)
    if names != expected:
        raise ValueError(
            "Wuji Hand v1 preset requires units in canonical dual-hand order: "
            f"expected={expected}, got={names}"
        )
    missing_surfaces = set(names) - set(surfaces)
    if missing_surfaces:
        raise ValueError(
            f"Wuji tactile surfaces are missing: {sorted(missing_surfaces)}"
        )
    overrides = unit_overrides or {}
    unknown = set(overrides) - set(names)
    if unknown:
        raise ValueError(f"unknown Wuji tactile unit overrides: {sorted(unknown)}")

    units = []
    for name in names:
        zone = next(
            zone for zone in WUJI_TACTILE_ZONES if name.endswith(f"_{zone}_patch")
        )
        unit = TactileSensorUnit(
            name=name,
            grid=replace(template, **dict(overrides.get(name, {}))),
            sample_hz=sample_hz,
            sensor_type="pressure_array",
            surface_name=zone,
        ).fitted_to(surfaces[name])
        units.append(unit)

    readouts = []
    relationships = []
    for side in ("left", "right"):
        side_names = tuple(f"{side}_wuji_{zone}_patch" for zone in WUJI_TACTILE_ZONES)
        layout = WujiHandTactileLayout.nominal_simulation(side_names)
        if hardware_valid_mask is not None:
            layout = layout.with_hardware_mask(hardware_valid_mask)
        positions = layout.local_taxel_positions(
            {name: surfaces[name].vertices_local_m for name in side_names}
        )
        readouts.append(
            TactileDeviceReadout(
                name=f"{side}_wuji_hand_v1",
                layout=layout,
                spec=WUJI_HAND_V1_READOUT,
                sample_hz=sample_hz,
                local_taxel_positions_m=positions,
            )
        )
        relationships.append(
            SensorRelationship(
                name=f"{side}_hand",
                kind="hand",
                unit_names=side_names,
                parameters={"side": side},
            )
        )
    return TactileSensorGroup(
        "wuji_hand_v1",
        units,
        readouts=readouts,
        relationships=relationships,
    )


@dataclass(frozen=True)
class WujiHandTactileFrame:
    """Compatibility frame matching the existing Wuji SDK-shaped API."""

    hand: str
    sequence: int
    timestamp_ms: int
    pressure: np.ndarray

    def __post_init__(self) -> None:
        if self.hand not in {"left", "right"}:
            raise ValueError("Wuji tactile hand must be 'left' or 'right'")
        if not 0 <= int(self.sequence) <= 0xFFFF:
            raise ValueError("Wuji tactile sequence must fit uint16")
        if not 0 <= int(self.timestamp_ms) <= 0xFFFFFFFF:
            raise ValueError("Wuji tactile timestamp_ms must fit uint32")
        pressure = np.asarray(self.pressure, dtype=np.float32)
        if pressure.shape != (WUJI_TACTILE_ROWS, WUJI_TACTILE_COLS):
            raise ValueError("Wuji tactile pressure must have shape (24, 32)")
        valid = ~np.isnan(pressure)
        if np.isinf(pressure[valid]).any() or (
            (pressure[valid] < 0.0) | (pressure[valid] > 1.0)
        ).any():
            raise ValueError("valid Wuji tactile pressure must be within [0, 1]")
        object.__setattr__(self, "pressure", pressure.copy())

    @property
    def valid_mask(self) -> np.ndarray:
        return ~np.isnan(self.pressure)


class WujiHandTactileEncoder:
    """Compatibility encoder backed by the generic tactile readout encoder."""

    def __init__(
        self,
        hand: str,
        *,
        layout: WujiHandTactileLayout | None = None,
        sample_hz: float = WUJI_TACTILE_MAX_SAMPLE_HZ,
    ) -> None:
        if hand not in {"left", "right"}:
            raise ValueError("Wuji tactile hand must be 'left' or 'right'")
        self.hand = hand
        self.layout = layout or WujiHandTactileLayout.nominal_simulation()
        self._encoder = TactileFrameEncoder(
            self.layout, WUJI_HAND_V1_READOUT, sample_hz=sample_hz
        )
        self.sample_hz = self._encoder.sample_hz

    @property
    def _sequence(self) -> int:
        return self._encoder._sequence

    @_sequence.setter
    def _sequence(self, value: int) -> None:
        self._encoder._sequence = int(value) % (1 << 16)

    def encode(
        self,
        pressure_pa_by_zone: Mapping[str, np.ndarray | float],
        *,
        timestamp_ms: int,
    ) -> WujiHandTactileFrame:
        frame = self._encoder.encode(pressure_pa_by_zone, timestamp=timestamp_ms)
        return WujiHandTactileFrame(
            hand=self.hand,
            sequence=frame.sequence,
            timestamp_ms=frame.timestamp,
            pressure=frame.values,
        )


__all__ = [
    "WUJI_HAND_V1_READOUT",
    "WUJI_TACTILE_COLS",
    "WUJI_TACTILE_MAX_PRESSURE_PA",
    "WUJI_TACTILE_MAX_SAMPLE_HZ",
    "WUJI_TACTILE_ROWS",
    "WUJI_TACTILE_ZONES",
    "WujiHandTactileEncoder",
    "WujiHandTactileFrame",
    "WujiHandTactileLayout",
    "create_wuji_hand_v1_sensor_group",
]
