"""Privileged task accounting, independent of thermal camera observations."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class CupGeometry:
    height: float
    inner_radius_top: float
    inner_radius_bottom: float
    bottom_thickness: float

    def __post_init__(self):
        values = tuple(vars(self).values())
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("cup dimensions must be finite and positive")
        if self.height <= self.bottom_thickness:
            raise ValueError("cup height must exceed its bottom thickness")

    def contains(self, points_local: np.ndarray) -> np.ndarray:
        z = points_local[:, 2]
        radius = self.inner_radius_bottom + (
            self.inner_radius_top - self.inner_radius_bottom
        ) * np.clip((z - self.bottom_thickness) / (self.height - self.bottom_thickness), 0, 1)
        return ((z >= self.bottom_thickness) & (z <= self.height)
                & (np.linalg.norm(points_local[:, :2], axis=1) <= radius))


@dataclass(frozen=True)
class Acceptance:
    """Synthetic engineering thresholds, frozen before an experiment begins."""

    target_temperature_c: float = 35.0
    mean_tolerance_c: float = 1.0
    max_local_error_c: float = 2.0
    hold_seconds: float = 0.5
    min_received_mass_kg: float = 0.005
    min_source_remaining_fraction: float = 0.05
    min_destination_retained_fraction: float = 0.95
    max_spilled_mass_kg: float = 0.002
    temperature_criterion: str = "mean_and_uniform"

    @property
    def protocol_id(self):
        version = 2 if self.temperature_criterion == "mean_only" else 1
        return f"thermal_partial_pour.{self.temperature_criterion}/v{version}"

    def __post_init__(self):
        if self.temperature_criterion not in ("mean_only", "mean_and_uniform"):
            raise ValueError("temperature_criterion must be mean_only or mean_and_uniform")
        numeric = {name: value for name, value in vars(self).items() if name != "temperature_criterion"}
        if not all(math.isfinite(v) for v in numeric.values()):
            raise ValueError("acceptance values must be finite")
        for name, value in numeric.items():
            if name != "target_temperature_c" and value < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.hold_seconds <= 0 or self.min_received_mass_kg <= 0:
            raise ValueError("hold duration and received mass must be positive")
        for name in ("min_source_remaining_fraction", "min_destination_retained_fraction"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in (0, 1]")


def rotation_xyzw(quaternion) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("pose quaternion must be finite and nonzero")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)],
    ])


class PourAccounting:
    def __init__(self, geometry: CupGeometry, acceptance: Acceptance, *,
                 source_count: int, masses_kg: np.ndarray, spill_height_m: float = 0.01):
        self.geometry = geometry
        self.acceptance = acceptance
        self.masses = np.asarray(masses_kg, dtype=np.float64)
        if self.masses.ndim != 1 or not np.isfinite(self.masses).all() or np.any(self.masses <= 0):
            raise ValueError("particle masses must be finite and positive")
        if not 0 < source_count < self.masses.size:
            raise ValueError("both cups must contain particles initially")
        if not math.isfinite(spill_height_m):
            raise ValueError("spill height must be finite")
        self.source_origin = np.arange(self.masses.size) < source_count
        self.initial_source_mass = float(self.masses[self.source_origin].sum())
        self.initial_destination_mass = float(self.masses[~self.source_origin].sum())
        self.spill_height_m = spill_height_m
        self._passing_since = None
        self._last_time = None

    def evaluate(self, time_s, positions_world, temperature_c, source_pose_xyzw,
                 destination_pose_xyzw) -> dict:
        positions = np.asarray(positions_world, dtype=np.float64)
        temperature = np.asarray(temperature_c, dtype=np.float64)
        source_pose = np.asarray(source_pose_xyzw, dtype=np.float64)
        destination_pose = np.asarray(destination_pose_xyzw, dtype=np.float64)
        if positions.shape != (self.masses.size, 3) or temperature.shape != self.masses.shape:
            raise ValueError("positions, temperature, and stable particle IDs must agree")
        if destination_pose.shape == (3,):
            destination_pose = np.concatenate(
                (destination_pose, np.array([0.0, 0.0, 0.0, 1.0]))
            )
        if source_pose.shape != (7,) or destination_pose.shape != (7,):
            raise ValueError("cup poses have invalid shape")
        if not all(np.isfinite(a).all() for a in (
            positions, temperature, source_pose, destination_pose
        )):
            raise ValueError("task accounting received nonfinite state")
        time_s = float(time_s)
        if not math.isfinite(time_s) or time_s < 0 or (
            self._last_time is not None and time_s < self._last_time
        ):
            raise ValueError("accounting time must be finite, nonnegative, and monotonic")
        self._last_time = time_s
        source_local = (positions - source_pose[:3]) @ rotation_xyzw(source_pose[3:])
        in_source = self.geometry.contains(source_local)
        destination_local = (
            positions - destination_pose[:3]
        ) @ rotation_xyzw(destination_pose[3:])
        in_destination = self.geometry.contains(destination_local)
        if np.any(in_source & in_destination):
            raise ValueError("overlapping cup interiors make particle accounting ambiguous")
        outside = ~(in_source | in_destination)
        spilled = outside & (positions[:, 2] <= self.spill_height_m)
        in_flight = outside & ~spilled
        locations = {"source": in_source, "destination": in_destination,
                     "spilled": spilled, "in_flight": in_flight}
        matrix = {
            origin_name: {name: float(self.masses[mask & origin].sum())
                          for name, mask in locations.items()}
            for origin_name, origin in (("source", self.source_origin),
                                         ("destination", ~self.source_origin))
        }
        mass = {name: float(self.masses[mask].sum()) for name, mask in locations.items()}
        dst_mass = mass["destination"]
        mean = std = spread = max_error = None
        if dst_mass > 0:
            values, weights = temperature[in_destination], self.masses[in_destination]
            mean = float(np.average(values, weights=weights))
            std = float(np.sqrt(np.average((values-mean)**2, weights=weights)))
            spread = float(np.ptp(values))
            max_error = float(np.max(np.abs(values-self.acceptance.target_temperature_c)))
        result = self.summarize(time_s, mass, matrix, mean, std, spread, max_error, self._passing_since)
        if not all(result["checks"].values()):
            self._passing_since = None
        elif self._passing_since is None:
            self._passing_since = time_s
        return result

    def summarize(self, time_s, mass, matrix, mean, std, spread, max_error, passing_since):
        """Format one observation without advancing the acceptance interval."""
        a = self.acceptance
        checks = {
            "mean_temperature": mean is not None and abs(mean-a.target_temperature_c) <= a.mean_tolerance_c,
            "local_temperature": max_error is not None and max_error <= a.max_local_error_c,
            "received_mass": matrix["source"]["destination"] >= a.min_received_mass_kg,
            "source_remaining": matrix["source"]["source"] >= a.min_source_remaining_fraction*self.initial_source_mass,
            "destination_retained": matrix["destination"]["destination"] >= a.min_destination_retained_fraction*self.initial_destination_mass,
            "spill": mass["spilled"] <= a.max_spilled_mass_kg,
        }
        local_temperature = checks["local_temperature"]
        if a.temperature_criterion == "mean_only":
            # Keep spatial error as diagnostic evidence, never as a required
            # condition for this explicitly revised acceptance protocol.
            del checks["local_temperature"]
        held = time_s - passing_since if passing_since is not None and all(checks.values()) else 0.0
        return {
            "time_s": time_s, "mass_kg": mass, "mass_by_origin_and_location_kg": matrix,
            "total_mass_kg": float(self.masses.sum()),
            "destination_mean_temperature_c": mean, "destination_std_temperature_c": std,
            "destination_temperature_range_c": spread, "destination_max_local_error_c": max_error,
            "holding_time_s": held, "checks": checks,
            "required_checks": list(checks), "diagnostic_checks": {"local_temperature": local_temperature},
            "temperature_criterion": a.temperature_criterion, "acceptance_protocol": a.protocol_id,
            "task_success": bool(all(checks.values()) and held+1e-12 >= a.hold_seconds),
            "metric_role": "privileged_simulation_evaluation",
        }
