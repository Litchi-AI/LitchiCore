"""Solver-independent tactile surface fitting and device readout layouts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np

from ._field import TactileGridConfig


def fit_tactile_surface_grid(
    vertices_local_m: np.ndarray,
    normal_local: np.ndarray,
    template: TactileGridConfig,
    *,
    padding_fraction: float = 0.05,
) -> TactileGridConfig:
    """Fit one regular field to an arbitrary sensing patch.

    Resolution and response parameters come from ``template``. Physical size,
    origin, tangent axes, normal axis, and minimum normal tolerance are derived
    independently for each surface. Multiple fitted grids can therefore share
    one batched output shape without pretending that a palm and distal finger
    have the same geometry.
    """

    vertices = np.asarray(vertices_local_m, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4:
        raise ValueError("tactile surface vertices must have shape (N>=4, 3)")
    if not np.isfinite(vertices).all():
        raise ValueError("tactile surface vertices must be finite")
    padding = float(padding_fraction)
    if not np.isfinite(padding) or padding < 0.0:
        raise ValueError("tactile surface padding_fraction must be nonnegative")

    normal = np.asarray(normal_local, dtype=np.float64).reshape(3)
    length = float(np.linalg.norm(normal))
    if not np.isfinite(normal).all() or length <= 1.0e-12:
        raise ValueError("tactile surface normal must be finite and nonzero")
    normal /= length
    origin = vertices.mean(axis=0)
    centered = vertices - origin
    _, _, principal_axes = np.linalg.svd(centered, full_matrices=False)
    tangent = None
    for candidate in principal_axes:
        projected = candidate - float(candidate @ normal) * normal
        projected_length = float(np.linalg.norm(projected))
        if projected_length > 1.0e-8:
            tangent = projected / projected_length
            break
    if tangent is None:
        raise ValueError("tactile surface cannot determine a tangent axis")
    bitangent = np.cross(normal, tangent)
    bitangent /= np.linalg.norm(bitangent)
    # cross(u, v) == normal, matching TactileGridConfig's right-handed frame.
    tangent = np.cross(bitangent, normal)
    tangent /= np.linalg.norm(tangent)

    coordinates = np.column_stack(
        (centered @ tangent, centered @ bitangent, centered @ normal)
    )
    u_min, u_max = float(coordinates[:, 0].min()), float(coordinates[:, 0].max())
    v_min, v_max = float(coordinates[:, 1].min()), float(coordinates[:, 1].max())
    u_padding = max((u_max - u_min) * padding, 1.0e-5)
    v_padding = max((v_max - v_min) * padding, 1.0e-5)
    normal_tolerance = max(
        float(template.normal_tolerance_m),
        float(np.max(np.abs(coordinates[:, 2]))) + 1.0e-4,
    )
    return replace(
        template,
        uv_bounds_m=(
            u_min - u_padding,
            u_max + u_padding,
            v_min - v_padding,
            v_max + v_padding,
        ),
        origin_local_m=tuple(float(value) for value in origin),
        u_axis_local=tuple(float(value) for value in tangent),
        v_axis_local=tuple(float(value) for value in bitangent),
        normal_axis_local=tuple(float(value) for value in normal),
        normal_tolerance_m=normal_tolerance,
    )


@dataclass(frozen=True)
class TactileMatrixLayout:
    """Route several moving sensing surfaces into one device matrix."""

    surface_names: tuple[str, ...]
    surface_index: np.ndarray
    hardware_valid_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.surface_names or len(set(self.surface_names)) != len(
            self.surface_names
        ):
            raise ValueError("tactile layout surface names must be unique")
        routing = np.asarray(self.surface_index, dtype=np.int16)
        if routing.ndim != 2 or min(routing.shape) < 2:
            raise ValueError("tactile surface_index must be a 2-D matrix")
        if ((routing < -1) | (routing >= len(self.surface_names))).any():
            raise ValueError("tactile surface_index contains an unknown surface")
        object.__setattr__(self, "surface_index", routing.copy())
        if self.hardware_valid_mask is not None:
            mask = np.asarray(self.hardware_valid_mask, dtype=bool)
            if mask.shape != routing.shape:
                raise ValueError("tactile hardware mask must match matrix shape")
            object.__setattr__(self, "hardware_valid_mask", mask.copy())

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(int(value) for value in self.surface_index.shape)

    @property
    def valid_mask(self) -> np.ndarray:
        if self.hardware_valid_mask is not None:
            return self.hardware_valid_mask.copy()
        return self.surface_index >= 0

    @property
    def valid_taxel_count(self) -> int:
        return int(self.valid_mask.sum())

    def with_hardware_mask(self, values: np.ndarray) -> "TactileMatrixLayout":
        source = np.asarray(values)
        if source.shape != self.shape:
            raise ValueError("tactile hardware mask/frame has the wrong shape")
        mask = source.astype(bool) if source.dtype == np.bool_ else np.isfinite(source)
        return type(self)(self.surface_names, self.surface_index, mask)

    def surface_cells(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        try:
            surface_id = self.surface_names.index(name)
        except ValueError as exc:
            raise KeyError(name) from exc
        return np.nonzero((self.surface_index == surface_id) & self.valid_mask)

    def local_taxel_positions(
        self,
        surface_vertices: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        """Place routed matrix cells on supplied moving surface vertices."""

        result = np.full((*self.shape, 3), np.nan, dtype=np.float32)
        for name in self.surface_names:
            rows, cols = self.surface_cells(name)
            if not len(rows):
                continue
            vertices = np.asarray(surface_vertices[name], dtype=np.float64)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
                raise ValueError(f"surface {name!r} vertices must have shape (N>=3, 3)")
            center = vertices.mean(axis=0)
            _, _, axes = np.linalg.svd(vertices - center, full_matrices=False)
            projected = (vertices - center) @ axes[:2].T
            row_span = max(int(rows.max() - rows.min()), 1)
            col_span = max(int(cols.max() - cols.min()), 1)
            row_alpha = (rows - rows.min()) / row_span
            col_alpha = (cols - cols.min()) / col_span
            targets = np.column_stack(
                (
                    projected[:, 0].min() + col_alpha * np.ptp(projected[:, 0]),
                    projected[:, 1].min() + row_alpha * np.ptp(projected[:, 1]),
                )
            )
            nearest = np.argmin(
                np.sum((targets[:, None, :] - projected[None, :, :]) ** 2, axis=2),
                axis=1,
            )
            result[rows, cols] = vertices[nearest].astype(np.float32)
        return result


@dataclass(frozen=True)
class TactileReadoutSpec:
    """Device-level scalar matrix contract independent of contact solver."""

    name: str
    channel: str
    minimum: float
    maximum: float
    max_sample_hz: float
    normalize: bool = True
    invalid_value: float = np.nan
    sequence_modulus: int = 1 << 16
    timestamp_modulus: int = 1 << 32

    def __post_init__(self) -> None:
        values = (self.minimum, self.maximum, self.max_sample_hz)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("tactile readout scales must be finite")
        if self.maximum <= self.minimum or self.max_sample_hz <= 0.0:
            raise ValueError("tactile readout range/sample rate must be positive")
        if self.sequence_modulus <= 0 or self.timestamp_modulus <= 0:
            raise ValueError("tactile readout counter moduli must be positive")


@dataclass(frozen=True)
class TactileMatrixFrame:
    spec_name: str
    channel: str
    sequence: int
    timestamp: int
    values: np.ndarray


class TactileFrameEncoder:
    """Resample surface fields and encode one hardware-shaped matrix."""

    def __init__(
        self,
        layout: TactileMatrixLayout,
        spec: TactileReadoutSpec,
        *,
        sample_hz: float,
    ) -> None:
        if not np.isfinite(sample_hz) or not 0.0 < sample_hz <= spec.max_sample_hz:
            raise ValueError(
                f"tactile sample_hz must be within (0, {spec.max_sample_hz:g}]"
            )
        self.layout = layout
        self.spec = spec
        self.sample_hz = float(sample_hz)
        self._sequence = 0

    @staticmethod
    def _resample_nearest(values: np.ndarray, height: int, width: int) -> np.ndarray:
        field = np.asarray(values, dtype=np.float32)
        if field.ndim != 2 or not field.size:
            raise ValueError("tactile surface fields must be nonempty 2-D arrays")
        rows = np.rint(np.linspace(0, field.shape[0] - 1, height)).astype(int)
        cols = np.rint(np.linspace(0, field.shape[1] - 1, width)).astype(int)
        return field[np.ix_(rows, cols)]

    def encode(
        self,
        values_by_surface: Mapping[str, np.ndarray | float],
        *,
        timestamp: int,
    ) -> TactileMatrixFrame:
        output = np.full(
            self.layout.shape, self.spec.invalid_value, dtype=np.float32
        )
        for name in self.layout.surface_names:
            rows, cols = self.layout.surface_cells(name)
            if not len(rows):
                continue
            source = np.asarray(values_by_surface.get(name, 0.0), dtype=np.float32)
            if source.ndim == 0:
                values = np.full(len(rows), float(source), dtype=np.float32)
            else:
                unique_rows = np.unique(rows)
                unique_cols = np.unique(cols)
                sampled = self._resample_nearest(
                    source, len(unique_rows), len(unique_cols)
                )
                row_lookup = {value: index for index, value in enumerate(unique_rows)}
                col_lookup = {value: index for index, value in enumerate(unique_cols)}
                values = np.asarray(
                    [
                        sampled[row_lookup[row], col_lookup[col]]
                        for row, col in zip(rows, cols, strict=True)
                    ],
                    dtype=np.float32,
                )
            values = np.nan_to_num(
                values,
                nan=self.spec.minimum,
                neginf=self.spec.minimum,
                posinf=self.spec.maximum,
            )
            values = np.clip(values, self.spec.minimum, self.spec.maximum)
            if self.spec.normalize:
                values = (values - self.spec.minimum) / (
                    self.spec.maximum - self.spec.minimum
                )
            output[rows, cols] = values
        unrouted = self.layout.valid_mask & (self.layout.surface_index < 0)
        output[unrouted] = 0.0 if self.spec.normalize else self.spec.minimum
        frame = TactileMatrixFrame(
            spec_name=self.spec.name,
            channel=self.spec.channel,
            sequence=self._sequence,
            timestamp=int(timestamp) % self.spec.timestamp_modulus,
            values=output,
        )
        self._sequence = (self._sequence + 1) % self.spec.sequence_modulus
        return frame


__all__ = [
    "TactileFrameEncoder",
    "TactileMatrixFrame",
    "TactileMatrixLayout",
    "TactileReadoutSpec",
    "fit_tactile_surface_grid",
]
