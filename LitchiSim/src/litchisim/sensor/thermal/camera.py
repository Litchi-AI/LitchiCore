"""Idealized apparent surface-temperature images from opaque fluid particles.

This is a hard-visibility observation adapter, not an infrared radiometry model
or a fluid/heat solver. It uses the same Warp kernels on CPU and CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import warp as wp

from ..base import SensorBase, SensorSpec


@dataclass(frozen=True)
class ThermalCameraConfig:
    """Pinhole optical camera; pixel centers are (column + .5, row + .5).

    Intrinsics map optical coordinates (+X right, +Y down, +Z forward) to
    pixels. Radius, near and far are metres; radius is an explicit spherical
    surface-reconstruction assumption, not an inferred material property.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    particle_radius_m: float
    near_m: float = 0.001
    far_m: float = 10.0

    def __post_init__(self) -> None:
        for name in ("width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("fx", "fy", "cx", "cy", "particle_radius_m", "near_m", "far_m"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if min(self.fx, self.fy, self.particle_radius_m, self.near_m) <= 0.0:
            raise ValueError("focal lengths, particle radius and near plane must be positive")
        if self.far_m <= self.near_m:
            raise ValueError("far_m must exceed near_m")


@dataclass(frozen=True)
class ThermalCameraReading:
    """Persistent device arrays shaped [height, width], reused by update().

    temperature_c is apparent surface temperature, depth_m is optical +Z
    depth, and valid is boolean. Both numeric fields are zero when invalid;
    the mask is mandatory because zero Celsius is a valid temperature.
    """

    temperature_c: wp.array
    depth_m: wp.array
    valid: wp.array


@wp.func
def _sphere_bounds(
    center: wp.vec3, radius: float, intrinsics: wp.vec4,
    width: int, height: int, near: float,
) -> wp.vec4i:
    # Project a bounding box conservatively, including off-axis spheres whose
    # centers lie outside the image and spheres intersecting the near plane.
    z0 = wp.max(center[2] - radius, near)
    z1 = wp.max(center[2] + radius, near)
    x0, x1 = center[0] - radius, center[0] + radius
    y0, y1 = center[1] - radius, center[1] + radius
    u0 = intrinsics[0] * wp.min(wp.min(x0 / z0, x0 / z1), wp.min(x1 / z0, x1 / z1)) + intrinsics[2]
    u1 = intrinsics[0] * wp.max(wp.max(x0 / z0, x0 / z1), wp.max(x1 / z0, x1 / z1)) + intrinsics[2]
    v0 = intrinsics[1] * wp.min(wp.min(y0 / z0, y0 / z1), wp.min(y1 / z0, y1 / z1)) + intrinsics[3]
    v1 = intrinsics[1] * wp.max(wp.max(y0 / z0, y0 / z1), wp.max(y1 / z0, y1 / z1)) + intrinsics[3]
    return wp.vec4i(
        int(wp.clamp(wp.floor(u0 - 0.5), 0.0, float(width))),
        int(wp.clamp(wp.ceil(u1 + 0.5), 0.0, float(width))),
        int(wp.clamp(wp.floor(v0 - 0.5), 0.0, float(height))),
        int(wp.clamp(wp.ceil(v1 + 0.5), 0.0, float(height))),
    )


@wp.func
def _front_surface_depth(center: wp.vec3, ray: wp.vec3, radius: float) -> float:
    # ray.z == 1, so the intersection parameter is optical Z, not ray range.
    a = wp.dot(ray, ray)
    b = wp.dot(ray, center)
    discriminant = b * b - a * (wp.dot(center, center) - radius * radius)
    depth = float(-1.0)
    if discriminant >= 0.0:
        depth = (b - wp.sqrt(discriminant)) / a
    return depth


@wp.kernel(enable_backward=False)
def _rasterize_particles(
    positions: wp.array(dtype=wp.vec3),
    camera_rotation: wp.mat33,
    camera_translation: wp.vec3,
    intrinsics: wp.vec4,
    radius: float, near: float, far: float,
    width: int, height: int, choose_owner: int,
    depth_buffer: wp.array2d(dtype=wp.float32),
    owner: wp.array2d(dtype=wp.int32),
):
    particle_id = wp.tid()
    center = camera_rotation * positions[particle_id] + camera_translation
    finite = wp.isfinite(center[0]) and wp.isfinite(center[1]) and wp.isfinite(center[2])
    if finite and center[2] + radius > near and center[2] - radius < far:
        bounds = _sphere_bounds(center, radius, intrinsics, width, height, near)
        for row in range(bounds[2], bounds[3]):
            for column in range(bounds[0], bounds[1]):
                ray = wp.vec3(
                    (float(column) + 0.5 - intrinsics[2]) / intrinsics[0],
                    (float(row) + 0.5 - intrinsics[3]) / intrinsics[1],
                    1.0,
                )
                depth = _front_surface_depth(center, ray, radius)
                if depth >= near and depth <= far:
                    if choose_owner == 0:
                        wp.atomic_min(depth_buffer, row, column, depth)
                    elif depth == depth_buffer[row, column]:
                        # A second pass resolves equal-depth ties deterministically
                        # without racing depth and temperature writes.
                        wp.atomic_min(owner, row, column, particle_id)


@wp.kernel(enable_backward=False)
def _read_visible_temperature(
    temperatures: wp.array(dtype=wp.float32),
    owner: wp.array2d(dtype=wp.int32),
    particle_depth: wp.array2d(dtype=wp.float32),
    occluder_depth: wp.array2d(dtype=wp.float32),
    output_temperature: wp.array2d(dtype=wp.float32),
    output_depth: wp.array2d(dtype=wp.float32),
    output_valid: wp.array2d(dtype=wp.bool),
):
    row, column = wp.tid()
    output_temperature[row, column] = 0.0
    output_depth[row, column] = 0.0
    output_valid[row, column] = False
    particle_id = owner[row, column]
    depth = particle_depth[row, column]
    blocker = occluder_depth[row, column]
    # +inf is known unobstructed; 0, negatives, -inf and NaN are unknown and
    # fail closed. A rigid surface wins an exact depth tie.
    if particle_id < temperatures.shape[0] and blocker > 0.0 and depth < blocker:
        temperature = temperatures[particle_id]
        if wp.isfinite(temperature):
            output_temperature[row, column] = temperature
            output_depth[row, column] = depth
            output_valid[row, column] = True


class ParticleThermalCamera(SensorBase):
    """Single-camera opaque-sphere observer with reusable device buffers.

    The caller supplies world-space fluid particles and their temperatures.
    world_from_camera maps optical camera coordinates into the SI world frame.
    No camera calibration or optical axes are inferred from a robot/viewer.
    Visibility is not differentiable. No particle IDs or bulk temperatures are
    exposed in the reading. This adapter has no temporal/exposure state.
    """

    def __init__(
        self,
        config: ThermalCameraConfig,
        *,
        world_from_camera: np.ndarray,
        device: wp.DeviceLike = "cpu",
    ) -> None:
        self.config = config
        self.device = wp.get_device(device)
        self._intrinsics = wp.vec4(config.fx, config.fy, config.cx, config.cy)
        self.set_world_from_camera(world_from_camera)
        shape = (config.height, config.width)
        self._depth_buffer = wp.empty(shape, dtype=wp.float32, device=self.device)
        self._owner = wp.empty(shape, dtype=wp.int32, device=self.device)
        self._unoccluded_depth = wp.full(shape, float("inf"), dtype=wp.float32, device=self.device)
        self.reading = ThermalCameraReading(
            wp.zeros(shape, dtype=wp.float32, device=self.device),
            wp.zeros(shape, dtype=wp.float32, device=self.device),
            wp.zeros(shape, dtype=wp.bool, device=self.device),
        )

    @property
    def spec(self) -> SensorSpec:
        return SensorSpec(
            sensor_type="thermal_camera",
            adapter="opaque_particle_surface",
            input_fields=("positions_world_m", "temperature_c", "world_from_camera", "occluder_optical_depth_m"),
            output_fields=("temperature_c", "depth_m", "valid"),
            differentiable=False,
        )

    def set_world_from_camera(self, world_from_camera: np.ndarray) -> None:
        """Set a finite rigid 4x4 optical-camera-to-world transform on the host."""
        transform = np.asarray(world_from_camera, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("world_from_camera must be a finite 4x4 matrix")
        rotation = transform[:3, :3]
        if (
            not np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0), atol=1.0e-6, rtol=0.0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-6, rtol=0.0)
            or not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1.0e-6)
        ):
            raise ValueError("world_from_camera must be a proper rigid transform")
        self._camera_rotation = wp.mat33(*rotation.T.reshape(-1).tolist())
        self._camera_translation = wp.vec3(*(-rotation.T @ transform[:3, 3]).tolist())

    def _validate_array(self, name: str, array: wp.array, dtype, shape) -> None:
        if not isinstance(array, wp.array) or array.dtype != dtype:
            raise TypeError(f"{name} must be a Warp array with dtype {dtype}")
        if array.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
        if array.device != self.device:
            raise ValueError(f"{name} must be on sensor device {self.device}")

    def update(
        self,
        positions_world: wp.array,
        temperature_c: wp.array,
        *,
        occluder_depth_m: wp.array | None = None,
    ) -> ThermalCameraReading:
        """Sample nearest visible sphere surfaces without host particle readback.

        Inputs: vec3 positions [P], float32 temperatures [P], and optional
        float32 rigid-scene optical Z depths [H,W] in this camera/pixel frame.
        +inf denotes known unobstructed rays. Zero/negative/NaN depths denote
        unknown rays and mask the result. Omission explicitly selects a scene
        with no rigid occlusion; it is not automatic wall or robot visibility.

        Invalid particle positions are omitted. A visible particle with invalid
        temperature masks the pixel rather than exposing a hotter particle
        behind it. Front surfaces outside [near_m, far_m] are clipped. Outputs
        are overwritten in place every call, including empty-particle calls.
        """
        if not isinstance(positions_world, wp.array) or positions_world.ndim != 1:
            raise TypeError("positions_world must be a one-dimensional Warp vec3 array")
        count = positions_world.shape[0]
        self._validate_array("positions_world", positions_world, wp.vec3, (count,))
        self._validate_array("temperature_c", temperature_c, wp.float32, (count,))
        occluder = self._unoccluded_depth if occluder_depth_m is None else occluder_depth_m
        self._validate_array("occluder_depth_m", occluder, wp.float32, (self.config.height, self.config.width))
        self._depth_buffer.fill_(float("inf"))
        self._owner.fill_(2_147_483_647)
        if count:
            common = [
                positions_world, self._camera_rotation, self._camera_translation,
                self._intrinsics, self.config.particle_radius_m, self.config.near_m,
                self.config.far_m, self.config.width, self.config.height,
            ]
            for choose_owner in (0, 1):
                wp.launch(
                    _rasterize_particles, dim=count,
                    inputs=common + [choose_owner],
                    outputs=[self._depth_buffer, self._owner], device=self.device,
                )
        wp.launch(
            _read_visible_temperature, dim=(self.config.height, self.config.width),
            inputs=[temperature_c, self._owner, self._depth_buffer, occluder],
            outputs=[self.reading.temperature_c, self.reading.depth_m, self.reading.valid],
            device=self.device,
        )
        return self.reading


__all__ = ["ParticleThermalCamera", "ThermalCameraConfig", "ThermalCameraReading"]
