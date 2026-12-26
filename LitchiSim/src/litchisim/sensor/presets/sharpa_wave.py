"""Sharpa Wave physical-device sensor-group preset."""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

from ..group import SensorRelationship
from ..tactile._field import TactileGridConfig
from ..tactile.contact_patch import MeshContactPatchConfig
from ..tactile.group import TactileSensorGroup, TactileSensorUnit


SHARPA_WAVE_TACTILE_ZONES = (
    "thumb",
    "index",
    "middle",
    "ring",
    "pinky",
)


def create_sharpa_wave_sensor_group(
    unit_names: Sequence[str],
    template: TactileGridConfig | None = None,
    *,
    sample_hz: float,
    unit_overrides: Mapping[str, Mapping[str, object]] | None = None,
) -> TactileSensorGroup:
    """Create the dual-hand Sharpa group from independent optical units."""

    expected = tuple(
        f"{side}_sharpa_{zone}_patch"
        for side in ("left", "right")
        for zone in SHARPA_WAVE_TACTILE_ZONES
    )
    names = tuple(str(name) for name in unit_names)
    if template is None:
        template = TactileGridConfig(
            width=240, height=240, spatial_response_sigma_m=0.00035,
            spatial_response_radius_m=0.00105, requires_grad=False,
            normal_stiffness_pa_per_m=1.056e9,
            rigid_contact_model="load_curvature",
            contact_patch=MeshContactPatchConfig(effective_modulus_pa=128.0e6),
        )
    if names != expected:
        raise ValueError(
            "Sharpa Wave preset requires units in canonical dual-hand order: "
            f"expected={expected}, got={names}"
        )
    overrides = unit_overrides or {}
    unknown = set(overrides) - set(names)
    if unknown:
        raise ValueError(f"unknown Sharpa tactile unit overrides: {sorted(unknown)}")
    units = []
    for name in names:
        zone = name.removeprefix("left_sharpa_").removeprefix(
            "right_sharpa_"
        ).removesuffix("_patch")
        grid = replace(template, **dict(overrides.get(name, {})))
        units.append(
            TactileSensorUnit(
                name=name,
                grid=grid,
                sample_hz=sample_hz,
                sensor_type="optical_deformation",
                surface_name=zone,
            )
        )
    relationships = tuple(
        SensorRelationship(
            name=f"{side}_hand",
            kind="hand",
            unit_names=tuple(
                f"{side}_sharpa_{zone}_patch"
                for zone in SHARPA_WAVE_TACTILE_ZONES
            ),
            parameters={"side": side},
        )
        for side in ("left", "right")
    )
    return TactileSensorGroup(
        "sharpa_wave",
        units,
        relationships=relationships,
    )


__all__ = [
    "SHARPA_WAVE_TACTILE_ZONES",
    "create_sharpa_wave_sensor_group",
]
