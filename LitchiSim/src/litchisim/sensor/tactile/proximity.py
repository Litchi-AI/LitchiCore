"""Geometry-only tactile preview for environments without contact forces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..base import SensorBase, SensorSpec


@dataclass(frozen=True)
class MeshProximityTactileInput:
    """Surface points and sensor poses used by a geometry-only observation."""

    target_points_world: np.ndarray
    sensor_poses_xyzw: Mapping[str, tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class MeshProximityTactileReading:
    """A non-force tactile proxy derived from mesh-to-surface distance."""

    sensor_names: tuple[str, ...]
    minimum_distance_m: np.ndarray
    proximity_map: np.ndarray
    contact_mask: np.ndarray
    raw_image: np.ndarray


def _rotation_matrix_xyzw(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("sensor quaternion must be finite xyzw")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1.0e-12:
        raise ValueError("sensor quaternion must be nonzero")
    x, y, z, w = quaternion / norm
    return np.asarray(
        (
            (
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ),
            (
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ),
            (
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ),
        ),
        dtype=np.float64,
    )


class MeshProximityTactileSensor(SensorBase):
    """Rasterize mesh proximity without claiming a solved contact force.

    This is intended for kinematic or custom mesh environments that expose a
    surface query but no contact impulses or forces. It is useful for
    diagnostics, but is deliberately separate from ``MeshTactileSensor``.
    """

    def __init__(
        self,
        reference_vertices_local: Mapping[str, np.ndarray],
        *,
        width: int = 80,
        height: int = 60,
        uv_bounds_m: tuple[float, float, float, float] = (
            -0.0085,
            0.0085,
            -0.0130,
            0.0115,
        ),
        origin_local_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        u_axis_local: tuple[float, float, float] = (0.0, -1.0, 0.0),
        v_axis_local: tuple[float, float, float] = (0.0, 0.0, 1.0),
        activation_distance_m: float = 0.003,
        contact_level: int = 5,
        smoothing_sigma_px: float = 1.0,
    ) -> None:
        self.names = tuple(str(name) for name in reference_vertices_local)
        if not self.names:
            raise ValueError("mesh proximity tactile sensors must not be empty")
        self.width = int(width)
        self.height = int(height)
        if self.width < 2 or self.height < 2:
            raise ValueError("mesh proximity tactile map must be at least 2x2")
        self.uv_bounds_m = tuple(float(value) for value in uv_bounds_m)
        u_min, u_max, v_min, v_max = self.uv_bounds_m
        if not u_min < u_max or not v_min < v_max:
            raise ValueError("mesh proximity tactile UV bounds must increase")
        self.activation_distance_m = float(activation_distance_m)
        if (
            not np.isfinite(self.activation_distance_m)
            or self.activation_distance_m <= 0.0
        ):
            raise ValueError("activation_distance_m must be positive and finite")
        self.contact_level = int(contact_level)
        if not 0 <= self.contact_level <= 255:
            raise ValueError("contact_level must lie in [0, 255]")
        self.smoothing_sigma_px = float(smoothing_sigma_px)
        if self.smoothing_sigma_px < 0.0:
            raise ValueError("smoothing_sigma_px must be nonnegative")

        origin = np.asarray(origin_local_m, dtype=np.float64)
        u_axis = np.asarray(u_axis_local, dtype=np.float64)
        v_axis = np.asarray(v_axis_local, dtype=np.float64)
        if not np.isclose(np.linalg.norm(u_axis), 1.0, atol=1.0e-5):
            raise ValueError("u_axis_local must be unit length")
        if not np.isclose(np.linalg.norm(v_axis), 1.0, atol=1.0e-5):
            raise ValueError("v_axis_local must be unit length")
        if not np.isclose(float(np.dot(u_axis, v_axis)), 0.0, atol=1.0e-5):
            raise ValueError("mesh proximity tactile axes must be orthogonal")

        self._vertices: dict[str, np.ndarray] = {}
        self._pixels: dict[
            str, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for name in self.names:
            vertices = np.asarray(
                reference_vertices_local[name], dtype=np.float64
            )
            if (
                vertices.ndim != 2
                or vertices.shape[1] != 3
                or len(vertices) == 0
                or not np.isfinite(vertices).all()
            ):
                raise ValueError(
                    f"reference vertices for {name!r} must have finite shape (N,3)"
                )
            relative = vertices - origin
            u = relative @ u_axis
            v = relative @ v_axis
            valid = (
                (u >= u_min)
                & (u <= u_max)
                & (v >= v_min)
                & (v <= v_max)
            )
            pixel_x = np.rint(
                (u - u_min) / (u_max - u_min) * (self.width - 1)
            ).astype(np.int32)
            pixel_y = np.rint(
                (v_max - v) / (v_max - v_min) * (self.height - 1)
            ).astype(np.int32)
            self._vertices[name] = vertices
            self._pixels[name] = (pixel_y, pixel_x, valid)

    @property
    def spec(self) -> SensorSpec:
        return SensorSpec(
            sensor_type="tactile",
            adapter="mesh_surface_proximity",
            input_fields=("sensor mesh poses", "target surface points"),
            output_fields=(
                "minimum_distance_m",
                "proximity_map",
                "contact_mask",
                "raw_image",
            ),
            differentiable=False,
        )

    def sample(
        self,
        sample: MeshProximityTactileInput,
    ) -> MeshProximityTactileReading:
        target = np.asarray(sample.target_points_world, dtype=np.float64)
        if (
            target.ndim != 2
            or target.shape[1] != 3
            or len(target) == 0
            or not np.isfinite(target).all()
        ):
            raise ValueError("target surface points must have finite shape (N,3)")
        missing = set(self.names) - set(sample.sensor_poses_xyzw)
        if missing:
            raise ValueError(f"missing sensor poses: {sorted(missing)}")

        tree = cKDTree(target)
        maps = np.zeros(
            (len(self.names), self.height, self.width), dtype=np.float32
        )
        minimum = np.empty(len(self.names), dtype=np.float32)
        for sensor_index, name in enumerate(self.names):
            position, quaternion = sample.sensor_poses_xyzw[name]
            position = np.asarray(position, dtype=np.float64)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError(
                    f"sensor position for {name!r} must be finite XYZ"
                )
            rotation = _rotation_matrix_xyzw(quaternion)
            world_vertices = self._vertices[name] @ rotation.T + position
            distances = np.asarray(tree.query(world_vertices)[0], dtype=np.float64)
            minimum[sensor_index] = float(distances.min())
            signal = 255.0 * np.clip(
                (self.activation_distance_m - distances)
                / self.activation_distance_m,
                0.0,
                1.0,
            )
            pixel_y, pixel_x, valid = self._pixels[name]
            np.maximum.at(
                maps[sensor_index],
                (pixel_y[valid], pixel_x[valid]),
                signal[valid],
            )
            maps[sensor_index] = ndimage.maximum_filter(
                maps[sensor_index], size=3, mode="constant"
            )
            if self.smoothing_sigma_px > 0.0:
                maps[sensor_index] = ndimage.gaussian_filter(
                    maps[sensor_index],
                    sigma=self.smoothing_sigma_px,
                    mode="constant",
                )

        proximity_map = np.clip(np.rint(maps), 0, 255).astype(np.uint8)
        return MeshProximityTactileReading(
            sensor_names=self.names,
            minimum_distance_m=minimum,
            proximity_map=proximity_map,
            contact_mask=proximity_map >= self.contact_level,
            raw_image=(255 - proximity_map).astype(np.uint8),
        )


__all__ = [
    "MeshProximityTactileInput",
    "MeshProximityTactileReading",
    "MeshProximityTactileSensor",
]
