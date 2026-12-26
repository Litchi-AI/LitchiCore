"""NPZ recording for dense tactile fields.

The schema intentionally mirrors the useful modalities emitted by optical
tactile sensors while retaining simulation-only force and pressure fields.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import TactileFieldReading


class TactileSequenceRecorder:
    """Collect host tactile fields and write a versioned compressed sequence.

    A single-sensor recording uses the same leading dimensions as the real
    Colighting capture: ``(T, H, W)`` images, ``(T, H, W, 3)`` point grids,
    and ``(T, 3)`` force.  Multi-sensor recordings retain an explicit sensor
    dimension after time.
    """

    SCHEMA_VERSION = "litchisim.tactile_field/v1"

    def __init__(
        self,
        output_path: str | Path,
        *,
        model: str = "simulated",
        squeeze_single_sensor: bool = True,
        force_proxy_gain: float = 0.12,
        force_proxy_active_threshold_mm: float = 0.02,
        include_simulation_fields: bool = True,
    ) -> None:
        self.output_path = Path(output_path)
        self.model = str(model)
        self.squeeze_single_sensor = bool(squeeze_single_sensor)
        self.force_proxy_gain = float(force_proxy_gain)
        self.force_proxy_active_threshold_mm = float(
            force_proxy_active_threshold_mm
        )
        self.include_simulation_fields = bool(include_simulation_fields)
        if not np.isfinite(self.force_proxy_gain):
            raise ValueError("force_proxy_gain must be finite")
        if (
            not np.isfinite(self.force_proxy_active_threshold_mm)
            or self.force_proxy_active_threshold_mm < 0.0
        ):
            raise ValueError(
                "force_proxy_active_threshold_mm must be finite and nonnegative"
            )
        self.times: list[float] = []
        self._first_field: TactileFieldReading | None = None
        self.fields: list[TactileFieldReading] = []
        self.raw_images: list[np.ndarray] = []
        self.contact_maps: list[np.ndarray] = []
        self.aggregate_forces: list[np.ndarray] = []

    def append(
        self,
        time_s: float,
        field: TactileFieldReading,
        *,
        aggregate_force_N: np.ndarray | None = None,
    ) -> None:
        """Append one host field at a simulation timestamp.

        ``aggregate_force_N`` is sensor-local. When omitted it is computed by
        summing the signed local force grid, which keeps ``force_xyz`` in the
        same coordinate frame as the real sensor record.
        """
        time_value = float(time_s)
        if not np.isfinite(time_value):
            raise ValueError("tactile recording time must be finite")
        if self.times and time_value <= self.times[-1]:
            raise ValueError("tactile recording times must be strictly increasing")
        if self._first_field is not None:
            first = self._first_field
            if field.sensor_names != first.sensor_names:
                raise ValueError("tactile sensor names changed during recording")
            if field.contact_depth_m.shape != first.contact_depth_m.shape:
                raise ValueError("tactile field shape changed during recording")

        if aggregate_force_N is None:
            force = np.asarray(
                field.force_grid_N.sum(axis=(1, 2)),
                dtype=np.float32,
            )
        else:
            force = np.asarray(aggregate_force_N, dtype=np.float32)
            expected = (len(field.sensor_names), 3)
            if force.shape == (3,) and len(field.sensor_names) == 1:
                force = force.reshape(1, 3)
            if force.shape != expected or not np.isfinite(force).all():
                raise ValueError(
                    "sensor-local aggregate_force_N must be finite with shape "
                    f"{expected}"
                )

        self.times.append(time_value)
        if self._first_field is None:
            self._first_field = field
        if self.include_simulation_fields:
            self.fields.append(field)
        self.raw_images.append(field.raw_image.copy())
        self.contact_maps.append(field.contact_map.copy())
        self.aggregate_forces.append(force.copy())

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        """Build the machine-readable sequence payload without writing it."""
        if self._first_field is None:
            raise RuntimeError("cannot serialize an empty tactile sequence")
        first = self._first_field

        def stack(name: str, dtype: np.dtype | type) -> np.ndarray:
            return np.asarray(
                np.stack([getattr(item, name) for item in self.fields]),
                dtype=dtype,
            )

        single_sensor = len(first.sensor_names) == 1

        def sensor_shape(array: np.ndarray) -> np.ndarray:
            if self.squeeze_single_sensor and single_sensor:
                return np.squeeze(array, axis=1)
            return array

        contact_map_full = np.asarray(
            np.stack(self.contact_maps),
            dtype=np.uint8,
        )
        sensor_count = len(first.sensor_names)
        depth_scale = np.asarray(first.depth_per_level_m, dtype=np.float32)
        if depth_scale.ndim == 0:
            depth_scale_per_sensor = np.full(
                sensor_count, float(depth_scale), dtype=np.float32
            )
            k_mm_per_gray: np.ndarray | np.float32 = np.float32(
                1.0e3 * depth_scale
            )
        else:
            depth_scale_per_sensor = depth_scale.reshape(sensor_count)
            k_mm_per_gray = 1.0e3 * depth_scale_per_sensor
        k_for_field = (1.0e3 * depth_scale_per_sensor)[None, :, None, None]

        reference_points = np.asarray(first.reference_points_m, dtype=np.float32)
        deformation_directions = np.asarray(
            first.deformation_directions, dtype=np.float32
        )
        if reference_points.ndim == 3:
            reference_points_per_sensor = np.broadcast_to(
                reference_points[None, ...],
                (sensor_count, *reference_points.shape),
            )
            deformation_directions_per_sensor = np.broadcast_to(
                deformation_directions[None, ...],
                (sensor_count, *deformation_directions.shape),
            )
        else:
            reference_points_per_sensor = reference_points
            deformation_directions_per_sensor = deformation_directions
        deformation_sign = np.asarray(
            first.deformation_sign, dtype=np.float32
        )
        if deformation_sign.ndim == 0:
            deformation_sign = np.full(
                sensor_count, float(deformation_sign), dtype=np.float32
            )
        else:
            deformation_sign = deformation_sign.reshape(sensor_count)
        # Match the hardware schema exactly: its public depth is the quantized
        # uint8 contact map multiplied by k.  Preserve the differentiable,
        # pre-quantization simulation field under an explicit additional key.
        depth_quantized_mm_full = (
            contact_map_full.astype(np.float32) * k_for_field
        )
        depth_quantized_m = 1.0e-3 * depth_quantized_mm_full
        point_grid_quantized_m = (
            reference_points_per_sensor[None, ...]
            + deformation_sign[None, :, None, None, None]
            * depth_quantized_m[..., None]
            * deformation_directions_per_sensor[None, ...]
        )
        force_full = np.asarray(self.aggregate_forces, dtype=np.float32)
        force_proxy_active = (
            depth_quantized_mm_full > self.force_proxy_active_threshold_mm
        )
        force_proxy_full = -self.force_proxy_gain * np.sum(
            deformation_directions_per_sensor[None, ...]
            * depth_quantized_mm_full[..., None]
            * force_proxy_active[..., None],
            axis=(2, 3),
            dtype=np.float32,
        )

        payload = {
            "schema_version": np.asarray(self.SCHEMA_VERSION),
            "coordinate_frame": np.asarray("sensor"),
            "model": np.asarray(self.model),
            "sensor_names": np.asarray(first.sensor_names),
            "time_s": np.asarray(self.times, dtype=np.float64),
            "seq": np.arange(1, len(self.times) + 1, dtype=np.int64),
            "k": np.asarray(k_mm_per_gray, dtype=np.float32),
            "raw_image": sensor_shape(
                np.asarray(np.stack(self.raw_images), dtype=np.uint8)
            ),
            "contact_map": sensor_shape(contact_map_full),
            "contact_depth_mm": sensor_shape(depth_quantized_mm_full),
            # This reproduces the real SDK's uncalibrated ray-weighted proxy.
            # The true physical simulation force remains in force_xyz_N.
            "force_xyz": sensor_shape(force_proxy_full),
            "points_grid_mm": sensor_shape(
                np.asarray(1.0e3 * point_grid_quantized_m, dtype=np.float32)
            ),
            "valid_mask": np.asarray(first.valid_mask, dtype=bool),
            # The true physical simulation force is always retained even in
            # compact real-compatible recordings.
            "force_xyz_source": np.asarray("contact_map_ray_proxy"),
            "force_xyz_proxy_gain": np.asarray(
                self.force_proxy_gain,
                dtype=np.float32,
            ),
            "force_xyz_proxy_active_threshold_mm": np.asarray(
                self.force_proxy_active_threshold_mm,
                dtype=np.float32,
            ),
            "force_xyz_N_units": np.asarray("N"),
            "force_xyz_N": sensor_shape(force_full),
            "surface_reference_mm": np.asarray(
                1.0e3 * first.reference_points_m,
                dtype=np.float32,
            ),
            "surface_normals": np.asarray(
                first.reference_normals,
                dtype=np.float32,
            ),
            "deformation_directions": np.asarray(
                first.deformation_directions,
                dtype=np.float32,
            ),
            "reference_image": np.asarray(
                first.reference_image,
                dtype=np.float32,
            ),
            "raw_image_kind": np.asarray("ideal_reference_minus_contact"),
            "taxel_area_mm2": np.asarray(
                1.0e6 * first.taxel_area_m2,
                dtype=np.float32,
            ),
            "sensor_origin_body_m": np.asarray(
                first.origin_local_m,
                dtype=np.float32,
            ),
            "sensor_axes_local": np.asarray(
                first.sensor_axes_local,
                dtype=np.float32,
            ),
            "k_mm_per_gray": np.asarray(
                k_mm_per_gray,
                dtype=np.float32,
            ),
        }
        if self.include_simulation_fields:
            # Continuous fields stay available for optimization instead of
            # forcing learning through uint8 values.
            depth_continuous_mm_full = 1.0e3 * stack(
                "contact_depth_m",
                np.float32,
            )
            point_grid_continuous_mm_full = 1.0e3 * stack(
                "points_grid_m",
                np.float32,
            )
            payload.update(
                contact_mask=sensor_shape(stack("contact_mask", bool)),
                contact_signal=sensor_shape(
                    stack("contact_signal", np.float32)
                ),
                raw_signal=sensor_shape(stack("raw_signal", np.float32)),
                contact_depth_continuous_mm=sensor_shape(
                    depth_continuous_mm_full
                ),
                marker_displacement_mm=sensor_shape(
                    1.0e3 * stack("marker_displacement_m", np.float32)
                ),
                shear_displacement_mm=sensor_shape(
                    1.0e3 * stack("shear_displacement_m", np.float32)
                ),
                force_grid_N=sensor_shape(
                    stack("force_grid_N", np.float32)
                ),
                normal_force_grid_N=sensor_shape(
                    stack("normal_force_N", np.float32)
                ),
                shear_force_grid_N=sensor_shape(
                    stack("shear_force_N", np.float32)
                ),
                pressure_grid_Pa=sensor_shape(
                    stack("pressure_Pa", np.float32)
                ),
                contact_weight=sensor_shape(
                    stack("contact_weight", np.float32)
                ),
                points_grid_continuous_mm=sensor_shape(
                    point_grid_continuous_mm_full
                ),
            )
        return payload

    def write(self) -> Path:
        """Write ``litchisim.tactile_field/v1`` data and return its path."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.output_path, **self.to_npz_dict())
        return self.output_path
