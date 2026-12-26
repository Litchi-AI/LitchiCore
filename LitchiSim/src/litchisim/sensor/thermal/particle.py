"""Differentiable thermal sensor for stable-ID particle environments."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import warp as wp

from ..base import SensorSpec
from .base import ThermalSensorBase


@wp.kernel(enable_backward=False)
def _build_thermal_neighbor_list(
    grid_id: wp.uint64,
    positions: wp.array(dtype=wp.vec3),
    smoothing_length: float,
    max_neighbors: int,
    neighbor_indices: wp.array2d(dtype=wp.int32),
    neighbor_counts: wp.array(dtype=wp.int32),
):
    """Snapshot discrete neighbor topology; gradients use the fixed snapshot."""
    particle_id = wp.tid()
    position = positions[particle_id]
    radius_squared = smoothing_length * smoothing_length
    count = int(0)
    query = wp.hash_grid_query(grid_id, position, smoothing_length)
    for neighbor_id in query:
        if neighbor_id == particle_id:
            continue
        delta = position - positions[neighbor_id]
        if wp.dot(delta, delta) >= radius_squared:
            continue
        if count < max_neighbors:
            neighbor_indices[particle_id, count] = neighbor_id
            count += 1
    neighbor_counts[particle_id] = count


_ADVANCE_KERNEL_CACHE: dict[int, wp.Kernel] = {}


@wp.kernel
def _zero_temperature_delta(
    temperature_delta: wp.array(dtype=wp.float32),
):
    temperature_delta[wp.tid()] = 0.0


@wp.kernel
def _finalize_temperature_step(
    temperature_in: wp.array(dtype=wp.float32),
    heat_rate: wp.array(dtype=wp.float32),
    ambient_temperature: wp.array(dtype=wp.float32),
    cooling_rate: wp.array(dtype=wp.float32),
    temperature_delta: wp.array(dtype=wp.float32),
    dt: float,
    temperature_out: wp.array(dtype=wp.float32),
):
    particle_id = wp.tid()
    temperature = temperature_in[particle_id]
    ambient_exchange = -cooling_rate[0] * (
        temperature - ambient_temperature[0]
    )
    temperature_out[particle_id] = (
        temperature
        + temperature_delta[particle_id]
        + dt * (ambient_exchange + heat_rate[particle_id])
    )


def _get_advance_temperature_kernel(max_neighbors: int) -> wp.Kernel:
    """Specialize the conservative pair loop for reliable Warp adjoints."""
    cached = _ADVANCE_KERNEL_CACHE.get(max_neighbors)
    if cached is not None:
        return cached

    @wp.kernel(module="unique")
    def advance_particle_temperature_pairs(
        positions: wp.array(dtype=wp.vec3),
        temperature_in: wp.array(dtype=wp.float32),
        neighbor_indices: wp.array2d(dtype=wp.int32),
        neighbor_counts: wp.array(dtype=wp.int32),
        smoothing_length: float,
        dt: float,
        diffusivity: wp.array(dtype=wp.float32),
        temperature_delta: wp.array(dtype=wp.float32),
    ):
        particle_id = wp.tid()
        position = positions[particle_id]
        temperature = temperature_in[particle_id]
        h2 = smoothing_length * smoothing_length

        neighbor_count = neighbor_counts[particle_id]
        for slot in range(wp.static(max_neighbors)):
            if slot < neighbor_count:
                neighbor_id = neighbor_indices[particle_id, slot]
                # Own each undirected edge at its lower particle ID.  The two
                # atomic updates are exactly equal and opposite, so even a
                # truncated topology cannot create or destroy net heat.
                if particle_id < neighbor_id:
                    delta = position - positions[neighbor_id]
                    normalized_r2 = wp.dot(delta, delta) / h2
                    compact = wp.max(0.0, 1.0 - normalized_r2)
                    weight = compact * compact * compact
                    pair_delta = (
                        dt
                        * diffusivity[0]
                        * weight
                        * (temperature_in[neighbor_id] - temperature)
                        / h2
                    )
                    wp.atomic_add(temperature_delta, particle_id, pair_delta)
                    wp.atomic_add(temperature_delta, neighbor_id, -pair_delta)

    _ADVANCE_KERNEL_CACHE[max_neighbors] = advance_particle_temperature_pairs
    return advance_particle_temperature_pairs


@dataclass(frozen=True)
class ThermalNeighborList:
    """Device-resident fixed topology used by one differentiable heat step."""

    indices: wp.array
    counts: wp.array


class ParticleThermalSensor(ThermalSensorBase):
    """Advect and diffuse temperature attached to persistent particle IDs.

    Advection is Lagrangian: temperature remains attached to each particle as
    the MPM/SPH solver moves ``positions``.  This class adds heat diffusion,
    optional per-particle heating, and ambient exchange.

    Neighbor discovery is discrete and therefore intentionally excluded from
    Warp's tape.  The differentiable thermal kernel treats that topology as
    fixed while retaining gradients with respect to temperatures, positions,
    heat rates, diffusivity, ambient temperature, and cooling rate.

    :meth:`step` reuses buffers for fast simulation. :meth:`advance` allocates
    an immutable topology snapshot and output, making it safe for multi-step
    differentiable rollouts.
    """

    def __init__(
        self,
        particle_count: int,
        *,
        device: str | wp.context.Device | None = None,
        initial_temperature: float | Sequence[float] | np.ndarray = 20.0,
        smoothing_length: float,
        diffusivity: float,
        ambient_temperature: float = 20.0,
        cooling_rate: float = 0.0,
        max_neighbors: int = 96,
        grid_dim: int | None = None,
        parameter_requires_grad: bool = False,
    ) -> None:
        self.particle_count = int(particle_count)
        if self.particle_count <= 0:
            raise ValueError("ParticleThermalSensor particle_count must be positive")

        self.smoothing_length = float(smoothing_length)
        self._diffusivity_value = float(diffusivity)
        self._cooling_rate_value = float(cooling_rate)
        ambient_value = float(ambient_temperature)
        if not math.isfinite(self.smoothing_length) or self.smoothing_length <= 0.0:
            raise ValueError("thermal smoothing_length must be positive and finite")
        if not math.isfinite(self._diffusivity_value) or self._diffusivity_value < 0.0:
            raise ValueError("thermal diffusivity must be finite and nonnegative")
        if not math.isfinite(self._cooling_rate_value) or self._cooling_rate_value < 0.0:
            raise ValueError("thermal cooling_rate must be finite and nonnegative")
        if not math.isfinite(ambient_value):
            raise ValueError("thermal ambient_temperature must be finite")

        self.max_neighbors = int(max_neighbors)
        if self.max_neighbors <= 0:
            raise ValueError("thermal max_neighbors must be positive")
        self._advance_kernel = _get_advance_temperature_kernel(
            self.max_neighbors
        )

        initial = np.asarray(initial_temperature, dtype=np.float32)
        if initial.ndim == 0:
            initial = np.full(
                self.particle_count, float(initial), dtype=np.float32
            )
        else:
            initial = initial.reshape(-1)
        if initial.shape != (self.particle_count,):
            raise ValueError(
                "initial_temperature must be scalar or have one value per particle"
            )
        if not np.isfinite(initial).all():
            raise ValueError("initial_temperature values must be finite")

        self.device = wp.get_device(device)
        self.temperature = wp.array(
            initial,
            dtype=wp.float32,
            device=self.device,
            requires_grad=True,
        )
        self._next_temperature = wp.empty(
            self.particle_count,
            dtype=wp.float32,
            device=self.device,
            requires_grad=True,
        )
        self._temperature_delta = wp.empty(
            self.particle_count,
            dtype=wp.float32,
            device=self.device,
            requires_grad=True,
        )
        self.heat_rate = wp.zeros(
            self.particle_count,
            dtype=wp.float32,
            device=self.device,
            requires_grad=parameter_requires_grad,
        )
        self.diffusivity = wp.array(
            [self._diffusivity_value],
            dtype=wp.float32,
            device=self.device,
            requires_grad=parameter_requires_grad,
        )
        self.ambient_temperature = wp.array(
            [ambient_value],
            dtype=wp.float32,
            device=self.device,
            requires_grad=parameter_requires_grad,
        )
        self.cooling_rate = wp.array(
            [self._cooling_rate_value],
            dtype=wp.float32,
            device=self.device,
            requires_grad=parameter_requires_grad,
        )

        resolved_grid_dim = (
            max(8, int(round(self.particle_count ** (1.0 / 3.0))) * 2)
            if grid_dim is None
            else int(grid_dim)
        )
        if resolved_grid_dim <= 0:
            raise ValueError("thermal grid_dim must be positive")
        self.grid = wp.HashGrid(
            resolved_grid_dim,
            resolved_grid_dim,
            resolved_grid_dim,
            device=self.device,
        )
        self._topology = self.allocate_topology()

    @property
    def spec(self) -> SensorSpec:
        return SensorSpec(
            sensor_type="thermal",
            adapter="stable_particle_hash_grid",
            input_fields=(
                "positions",
                "stable particle ids",
                "temperature",
                "heat_rate",
            ),
            output_fields=("temperature", "neighbor topology"),
            differentiable=True,
        )

    def allocate_topology(self) -> ThermalNeighborList:
        """Allocate a neighbor snapshot on the sensor device."""
        return ThermalNeighborList(
            indices=wp.empty(
                (self.particle_count, self.max_neighbors),
                dtype=wp.int32,
                device=self.device,
            ),
            counts=wp.empty(
                self.particle_count,
                dtype=wp.int32,
                device=self.device,
            ),
        )

    def _validate_positions(self, positions: wp.array) -> None:
        if not isinstance(positions, wp.array) or positions.dtype != wp.vec3:
            raise TypeError("thermal positions must be wp.array(dtype=wp.vec3)")
        if positions.ndim != 1 or positions.shape[0] != self.particle_count:
            raise ValueError("thermal positions must contain one vec3 per particle")
        if positions.device != self.device:
            raise ValueError(
                f"thermal position device {positions.device} does not match {self.device}"
            )

    def _validate_scalar_array(self, name: str, array: wp.array) -> None:
        if not isinstance(array, wp.array) or array.dtype != wp.float32:
            raise TypeError(f"thermal {name} must be wp.array(dtype=wp.float32)")
        if array.ndim != 1 or array.shape[0] != self.particle_count:
            raise ValueError(f"thermal {name} must have one value per particle")
        if array.device != self.device:
            raise ValueError(
                f"thermal {name} device {array.device} does not match {self.device}"
            )

    def _validate_dt(self, dt: float) -> float:
        value = float(dt)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("thermal dt must be positive and finite")
        # Each compact weight is <= 1, so max_neighbors gives a conservative
        # explicit-Euler stability bound for the graph Laplacian.
        rate = (
            self.max_neighbors * self._diffusivity_value
            / (self.smoothing_length * self.smoothing_length)
            + self._cooling_rate_value
        )
        if value * rate > 1.0 + 1.0e-6:
            raise ValueError(
                "thermal explicit step is unstable: require "
                "dt * (max_neighbors * diffusivity / smoothing_length^2 "
                "+ cooling_rate) <= 1"
            )
        return value

    def build_topology(
        self,
        positions: wp.array,
        topology: ThermalNeighborList | None = None,
    ) -> ThermalNeighborList:
        """Build a fixed neighbor list with Warp HashGrid acceleration.

        The topology launch uses ``record_tape=False`` because neighbor
        membership is discrete. Continuous distance weights are evaluated by
        the differentiable temperature kernel.
        """
        self._validate_positions(positions)
        output = self.allocate_topology() if topology is None else topology
        self.grid.build(positions, self.smoothing_length)
        wp.launch(
            _build_thermal_neighbor_list,
            dim=self.particle_count,
            inputs=[
                self.grid.id,
                positions,
                self.smoothing_length,
                self.max_neighbors,
            ],
            outputs=[output.indices, output.counts],
            device=self.device,
            record_tape=False,
        )
        return output

    def evaluate(
        self,
        positions: wp.array,
        temperature_in: wp.array,
        dt: float,
        *,
        heat_rate: wp.array | None = None,
        topology: ThermalNeighborList | None = None,
        temperature_out: wp.array | None = None,
        temperature_delta: wp.array | None = None,
    ) -> wp.array:
        """Evaluate one differentiable heat step for a supplied topology."""
        self._validate_positions(positions)
        self._validate_scalar_array("temperature_in", temperature_in)
        source = self.heat_rate if heat_rate is None else heat_rate
        self._validate_scalar_array("heat_rate", source)
        if topology is None:
            topology = self.build_topology(positions)
        if temperature_out is None:
            temperature_out = wp.empty(
                self.particle_count,
                dtype=wp.float32,
                device=self.device,
                requires_grad=True,
            )
        else:
            self._validate_scalar_array("temperature_out", temperature_out)
        if temperature_delta is None:
            temperature_delta = wp.empty(
                self.particle_count,
                dtype=wp.float32,
                device=self.device,
                requires_grad=True,
            )
        else:
            self._validate_scalar_array("temperature_delta", temperature_delta)

        step_dt = self._validate_dt(dt)
        wp.launch(
            _zero_temperature_delta,
            dim=self.particle_count,
            outputs=[temperature_delta],
            device=self.device,
        )
        wp.launch(
            self._advance_kernel,
            dim=self.particle_count,
            inputs=[
                positions,
                temperature_in,
                topology.indices,
                topology.counts,
                self.smoothing_length,
                step_dt,
                self.diffusivity,
            ],
            outputs=[temperature_delta],
            device=self.device,
        )
        wp.launch(
            _finalize_temperature_step,
            dim=self.particle_count,
            inputs=[
                temperature_in,
                source,
                self.ambient_temperature,
                self.cooling_rate,
                temperature_delta,
                step_dt,
            ],
            outputs=[temperature_out],
            device=self.device,
        )
        return temperature_out

    def advance(
        self,
        positions: wp.array,
        temperature_in: wp.array,
        dt: float,
        *,
        heat_rate: wp.array | None = None,
    ) -> wp.array:
        """Allocate an independent topology and output for Tape rollouts."""
        topology = self.build_topology(positions)
        return self.evaluate(
            positions,
            temperature_in,
            dt,
            heat_rate=heat_rate,
            topology=topology,
        )

    def step(
        self,
        positions: wp.array,
        dt: float,
        *,
        heat_rate: wp.array | None = None,
        substeps: int = 1,
    ) -> wp.array:
        """Advance internal temperature with reusable runtime buffers.

        ``substeps`` holds the discovered particle topology fixed while
        subdividing the scalar integration interval.  This permits a caller to
        satisfy the explicit heat-step stability bound without rebuilding the
        unchanged spatial neighbor list or changing the mechanical timestep.
        """
        if type(substeps) is not int or substeps <= 0:
            raise ValueError("thermal substeps must be a positive integer")
        self.build_topology(positions, self._topology)
        step_dt = float(dt) / substeps
        for _ in range(substeps):
            self.evaluate(
                positions,
                self.temperature,
                step_dt,
                heat_rate=heat_rate,
                topology=self._topology,
                temperature_out=self._next_temperature,
                temperature_delta=self._temperature_delta,
            )
            self.temperature, self._next_temperature = (
                self._next_temperature,
                self.temperature,
            )
        return self.temperature

    def set_temperature(
        self, values: float | Sequence[float] | np.ndarray
    ) -> None:
        """Assign runtime temperatures from host data outside a Tape."""
        array = np.asarray(values, dtype=np.float32)
        if array.ndim == 0:
            self.temperature.fill_(float(array))
            return
        array = array.reshape(-1)
        if array.shape != (self.particle_count,) or not np.isfinite(array).all():
            raise ValueError("temperature must have one finite value per particle")
        self.temperature.assign(array)

    def set_heat_rate(
        self, values: float | Sequence[float] | np.ndarray
    ) -> None:
        """Set per-particle heating rates in degrees per second."""
        array = np.asarray(values, dtype=np.float32)
        if array.ndim == 0:
            if not math.isfinite(float(array)):
                raise ValueError("heat rate must be finite")
            self.heat_rate.fill_(float(array))
            return
        array = array.reshape(-1)
        if array.shape != (self.particle_count,) or not np.isfinite(array).all():
            raise ValueError("heat_rate must have one finite value per particle")
        self.heat_rate.assign(array)
