"""Reproducible OVRTX lighting profiles resolved by the host launcher."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any


@dataclass(frozen=True)
class OVRTXLighting:
    """Renderer-side lighting values passed verbatim to the isolated worker."""

    preset: str
    key_intensity: float
    key_angle_deg: float
    ambient_intensity: float
    color_temperature_k: float | None
    background_rgb: tuple[float, float, float] | None
    dome_visible_in_primary_ray: bool
    key_rotation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    def as_manifest(self) -> dict[str, Any]:
        return asdict(self)


_PRESETS = {
    "legacy_bright": OVRTXLighting(
        preset="legacy_bright",
        key_intensity=3000.0,
        key_angle_deg=4.0,
        ambient_intensity=350.0,
        color_temperature_k=None,
        background_rgb=None,
        dome_visible_in_primary_ray=True,
    ),
    "neutral_studio_v1": OVRTXLighting(
        preset="neutral_studio_v1",
        key_intensity=1600.0,
        key_angle_deg=10.0,
        ambient_intensity=120.0,
        color_temperature_k=5500.0,
        background_rgb=(0.10, 0.11, 0.13),
        dome_visible_in_primary_ray=False,
    ),
}


def lighting_preset_names() -> tuple[str, ...]:
    return tuple(_PRESETS)


def resolve_lighting(
    preset: str = "neutral_studio_v1",
    *,
    key_intensity: float | None = None,
    key_angle_deg: float | None = None,
    ambient_intensity: float | None = None,
    background_rgb: tuple[float, float, float] | None = None,
) -> OVRTXLighting:
    """Resolve a named profile plus optional numeric overrides."""

    if preset not in _PRESETS:
        raise ValueError(
            f"unknown OVRTX lighting preset {preset!r}; "
            f"choose from {lighting_preset_names()}"
        )
    values = _PRESETS[preset]
    overrides: dict[str, Any] = {}
    if key_intensity is not None:
        overrides["key_intensity"] = float(key_intensity)
    if key_angle_deg is not None:
        overrides["key_angle_deg"] = float(key_angle_deg)
    if ambient_intensity is not None:
        overrides["ambient_intensity"] = float(ambient_intensity)
    if background_rgb is not None:
        overrides["background_rgb"] = tuple(float(value) for value in background_rgb)
    values = replace(values, **overrides)
    if values.key_intensity < 0.0 or values.ambient_intensity < 0.0:
        raise ValueError("OVRTX light intensities must be non-negative")
    if values.key_angle_deg <= 0.0:
        raise ValueError("OVRTX key light angle must be positive")
    if values.background_rgb is not None and (
        len(values.background_rgb) != 3
        or any(value < 0.0 or value > 1.0 for value in values.background_rgb)
    ):
        raise ValueError("OVRTX background RGB must contain three values in [0, 1]")
    return values
