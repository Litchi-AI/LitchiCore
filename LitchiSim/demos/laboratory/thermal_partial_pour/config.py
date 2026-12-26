"""Validated task-local motion controls for the supplied-robot pouring scene."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class PourMotionConfig:
    initial_position_zup: tuple[float, float, float]
    max_tilt_degrees: float = 75.0
    tilt_start_s: float = 0.4
    tilt_duration_s: float = 0.8
    hold_s: float = 0.2
    return_duration_s: float = 0.8
    pour_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    spout_target_zup: tuple[float, float, float] | None = None
    spout_local_point_m: tuple[float, float, float] | None = None
    spout_blend_angles_degrees: tuple[float, float] = (40.0, 60.0)
    spout_sweep_radius_m: float = 0.0

    def __post_init__(self):
        for name in ("initial_position_zup", "pour_offset_m"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"robot.pour.{name} must contain three finite values")
        limits = {"max_tilt_degrees": (0., 110.), "tilt_start_s": (0., 4.),
                  "tilt_duration_s": (.4, 2.), "hold_s": (0., 6.), "return_duration_s": (.4, 2.)}
        for name, (lo, hi) in limits.items():
            value = getattr(self, name)
            if not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"robot.pour.{name} must lie in [{lo}, {hi}]")
        if np.any(np.abs(self.pour_offset_m) > .15):
            raise ValueError("robot.pour.pour_offset_m components must lie in [-.15, .15] m")
        if (self.spout_target_zup is None) != (self.spout_local_point_m is None):
            raise ValueError("spout target and local point must be supplied together")
        for name in ("spout_target_zup", "spout_local_point_m"):
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value, dtype=float)
                if value.shape != (3,) or not np.isfinite(value).all():
                    raise ValueError(f"robot.pour.{name} must contain three finite values")
        angles = np.asarray(self.spout_blend_angles_degrees, dtype=float)
        if (angles.shape != (2,) or not np.isfinite(angles).all()
                or not 0.0 < angles[0] < angles[1] <= 110.0):
            raise ValueError("spout blend angles must satisfy 0 < start < end <= 110 degrees")
        radius = self.spout_sweep_radius_m
        if not math.isfinite(radius) or not 0.0 <= radius <= .01:
            raise ValueError("spout sweep radius must lie in [0, .01] m")
        if radius > 0.0 and (self.spout_target_zup is None or self.hold_s <= 0.0
                            or self.max_tilt_degrees < angles[1]):
            raise ValueError("spout sweep needs an anchor, positive hold and completed blend")

    @property
    def completion_time_s(self):
        return self.tilt_start_s + self.tilt_duration_s + self.hold_s + self.return_duration_s

    def fraction(self, time_s):
        time_s = float(time_s)
        if not math.isfinite(time_s):
            raise ValueError("motion time must be finite")
        if time_s <= self.tilt_start_s:
            return 0.
        if time_s < self.tilt_start_s+self.tilt_duration_s:
            u = (time_s-self.tilt_start_s)/self.tilt_duration_s
        elif time_s <= self.tilt_start_s+self.tilt_duration_s+self.hold_s:
            return 1.
        else:
            u = 1.-(time_s-self.tilt_start_s-self.tilt_duration_s-self.hold_s)/self.return_duration_s
            u = max(u, 0.)
        return float(u*u*(3.-2.*u))

    def pose(self, time_s):
        fraction = self.fraction(time_s)
        transform = np.eye(4)
        transform[:3, 3] = np.asarray(self.initial_position_zup) + fraction*np.asarray(self.pour_offset_m)
        transform[:3, :3] = Rotation.from_euler("y", fraction*self.max_tilt_degrees, degrees=True).as_matrix()
        if self.spout_target_zup is not None:
            start, end = self.spout_blend_angles_degrees
            blend = np.clip((fraction*self.max_tilt_degrees-start)/(end-start), 0.0, 1.0)
            blend = blend*blend*(3.0-2.0*blend)
            target = np.asarray(self.spout_target_zup, dtype=float).copy()
            if self.spout_sweep_radius_m > 0.0:
                phase = np.clip((float(time_s)-self.tilt_start_s-self.tilt_duration_s)/self.hold_s, 0.0, 1.0)
                phase = phase*phase*(3.0-2.0*phase)
                angle = 2.0*math.pi*phase
                # One smooth closed circle, starting/ending at the anchor.
                target += self.spout_sweep_radius_m*np.array([1.0-math.cos(angle), math.sin(angle), 0.0])
            anchored_position = target-transform[:3, :3]@np.asarray(self.spout_local_point_m)
            transform[:3, 3] = (1.0-blend)*transform[:3, 3]+blend*anchored_position
        return transform


def checked_transform(value, name):
    transform = np.asarray(value, dtype=float)
    if transform.shape != (4,4) or not np.isfinite(transform).all():
        raise ValueError(f"{name} must be a finite 4x4 transform")
    if not np.allclose(transform[3], [0,0,0,1]) or not np.allclose(transform[:3,:3].T@transform[:3,:3], np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(transform[:3,:3]), 1., atol=1e-6):
        raise ValueError(f"{name} must be a proper rigid transform")
    return transform


def validate_cup_collision_exterior(collision):
    """Reject SDF backing that changes the declared cup's exterior envelope.

    The shared pouring mesh places backing outside its clearance-adjusted
    cavity. This thermal task must keep that collider within the nominal cup
    radii and above the nominal bottom, preserving scene/accounting geometry.
    """
    names = ("height", "radius_top", "radius_bottom", "inner_radius_top",
             "inner_radius_bottom", "bottom_thickness")
    values = {name: float(collision[name]) for name in names}
    values.update({name: float(collision.get(name, 0.0))
                   for name in ("particle_clearance", "sdf_backing_thickness")})
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError("cups.collision dimensions and backing must be finite")
    if not (0.0 < values["inner_radius_top"] < values["radius_top"]
            and 0.0 < values["inner_radius_bottom"] < values["radius_bottom"]
            and 0.0 < values["bottom_thickness"] < values["height"]):
        raise ValueError("invalid thermal-pouring cup collision profile")
    clearance, backing = values["particle_clearance"], values["sdf_backing_thickness"]
    if min(clearance, backing) < 0.0:
        raise ValueError("cups.collision clearance and backing must be nonnegative")
    if (clearance >= min(values["inner_radius_top"], values["inner_radius_bottom"])
            or values["bottom_thickness"] + clearance >= values["height"]):
        raise ValueError("cup particle clearance closes the cavity")
    limits = {
        "top radius": values["radius_top"] - values["inner_radius_top"] + clearance,
        "bottom radius": values["radius_bottom"] - values["inner_radius_bottom"] + clearance,
        "floor": values["bottom_thickness"] + clearance,
    }
    exceeded = [name for name, limit in limits.items() if backing > limit + 1e-12]
    if exceeded:
        raise ValueError(
            "cups.collision.sdf_backing_thickness expands beyond the nominal cup exterior "
            f"({', '.join(exceeded)}); got {backing:.9g} m, maximum preserving "
            f"all exterior bounds is {min(limits.values()):.9g} m"
        )


def resolve_camera_response(camera):
    """Resolve the demo's portable response while honoring explicit per-recipe overrides."""
    preset = camera.get("response_preset")
    if preset is None:
        return camera
    if preset != "fixed_scene":
        raise ValueError(f"unknown thermal camera response preset {preset!r}")
    path = Path(__file__).with_name("fixed_scene_camera.json")
    surfaces = json.loads(path.read_text(encoding="utf8"))["pour_surface_response"]
    settings = {**surfaces, **camera}
    profile = camera.get("profile", {})
    if not isinstance(profile, dict):
        raise ValueError("fixed_scene requires a full-frame sensor profile mapping")
    settings["profile"] = {"path": str(path), **profile}
    return settings
