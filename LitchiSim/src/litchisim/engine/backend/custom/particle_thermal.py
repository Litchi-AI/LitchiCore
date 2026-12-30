"""Device heat transport for stable-ID particle environments."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import warp as wp


@wp.func
def _heat_error(p: wp.vec3, t: float, heat: float, alpha: float, ambient: float, rate: float):
    if (not wp.isfinite(p[0]) or not wp.isfinite(p[1]) or not wp.isfinite(p[2])
            or not wp.isfinite(t) or not wp.isfinite(heat)):
        return 1
    if (not wp.isfinite(alpha) or alpha < 0.0 or not wp.isfinite(rate)
            or rate < 0.0 or not wp.isfinite(ambient)):
        return 2
    return 0


@wp.func
def _heat_pair(r2: float, h2: float, difference: float, dt: float, alpha: float):
    compact = wp.max(0.0, 1.0 - r2 / h2)
    weight = compact * compact * compact
    return wp.vec2(weight, dt * alpha * weight * difference / h2)


@wp.func
def _write_heat(
    i: int, world: int, count: int, degree: float, change: float, limit: int,
    t: float, heat: float, alpha: float, ambient: float, rate: float, dt: float, h2: float,
    output: wp.array(dtype=float), errors: wp.array(dtype=wp.int32),
):
    if count > limit:
        wp.atomic_max(errors, world, 3)
        output[i] = wp.nan
        return
    if dt * (degree * alpha / h2 + rate) > 1.0 + 1.0e-6:
        wp.atomic_max(errors, world, 4)
        output[i] = wp.nan
        return
    result = t + change + dt * (-rate * (t - ambient) + heat)
    if not wp.isfinite(result):
        wp.atomic_max(errors, world, 1)
    output[i] = result


@wp.kernel(enable_backward=False)
def _dense_heat_step(
    positions: wp.array(dtype=wp.vec3),
    temperature: wp.array(dtype=float),
    heat_rate: wp.array(dtype=float),
    diffusivity: wp.array(dtype=float),
    ambient: wp.array(dtype=float),
    cooling: wp.array(dtype=float),
    width: int,
    h: float,
    limit: int,
    dt: float,
    output: wp.array(dtype=float),
    errors: wp.array(dtype=wp.int32),
):
    """Gather both directions of each compact pair in stable particle order."""
    world, local = wp.tid()
    first = world * width
    i = first + local
    p = positions[i]
    t = temperature[i]
    alpha = diffusivity[0]
    rate = cooling[0]
    code = _heat_error(p, t, heat_rate[i], alpha, ambient[0], rate)
    if code != 0:
        wp.atomic_max(errors, world, code)
        output[i] = wp.nan
        return

    # Threads in the same world read the same neighbor concurrently. Do not
    # truncate: a directed prefix would destroy the equal-and-opposite flux.
    h2 = h * h
    degree = float(0.0)
    change = float(0.0)
    count = int(0)
    for j in range(first, first + width):
        d = p - positions[j]
        r2 = wp.dot(d, d)
        if j != i and r2 < h2:
            pair = _heat_pair(r2, h2, temperature[j] - t, dt, alpha)
            count += 1
            degree += pair[0]
            change += pair[1]

    _write_heat(i, world, count, degree, change, limit, t, heat_rate[i], alpha,
                ambient[0], rate, dt, h2, output, errors)


@wp.func
def _thermal_cell(p: wp.vec3, h: float):
    # Round the bin width up slightly. Use the physical radius in the
    # distance test below, including at a bin face.
    v = p / (h * 1.0001)
    return wp.vec3i(int(wp.floor(v[0])), int(wp.floor(v[1])), int(wp.floor(v[2])))


@wp.func
def _thermal_key(world: int, cell: wp.vec3i, side: int):
    mask = side - 1
    return ((world * side + (cell[0] & mask)) * side + (cell[1] & mask)) * side + (cell[2] & mask)


@wp.kernel(enable_backward=False)
def _scatter_thermal_keys(
    positions: wp.array(dtype=wp.vec3), width: int, side: int, h: float,
    keys: wp.array(dtype=int), ids: wp.array(dtype=int),
):
    i = wp.tid()
    p = positions[i]
    if not wp.isfinite(p[0]) or not wp.isfinite(p[1]) or not wp.isfinite(p[2]):
        # The update kernel reports the invalid position using the original ID.
        p = wp.vec3(0.0)
    keys[i] = _thermal_key(i // width, _thermal_cell(p, h), side)
    ids[i] = i


@wp.kernel(enable_backward=False)
def _thermal_ranges(
    keys: wp.array(dtype=int), n: int, bounds: wp.array2d(dtype=int),
    ids: wp.array(dtype=int), positions: wp.array(dtype=wp.vec3),
    temperature: wp.array(dtype=float), packed: wp.array(dtype=wp.vec4),
):
    i = wp.tid()
    j = ids[i]
    p = positions[j]
    packed[i] = wp.vec4(p[0], p[1], p[2], temperature[j])
    cell = keys[i]
    if i == 0 or keys[i - 1] != cell:
        bounds[cell, 0] = i
    if i == n - 1 or keys[i + 1] != cell:
        bounds[cell, 1] = i + 1


@wp.kernel(enable_backward=False)
def _refresh_temperature(
    ids: wp.array(dtype=int), temperature: wp.array(dtype=float), packed: wp.array(dtype=wp.vec4),
):
    i = wp.tid()
    packed[i][3] = temperature[ids[i]]


@wp.kernel(enable_backward=False)
def _stream_heat_step(
    ids: wp.array(dtype=int), bounds: wp.array2d(dtype=int), side: int,
    packed: wp.array(dtype=wp.vec4),
    heat_rate: wp.array(dtype=float),
    diffusivity: wp.array(dtype=float),
    ambient: wp.array(dtype=float),
    cooling: wp.array(dtype=float),
    width: int,
    h: float,
    limit: int,
    dt: float,
    output: wp.array(dtype=float),
    errors: wp.array(dtype=wp.int32),
):
    # A sorted read-only snapshot removes the inner-loop gather through
    # particle IDs. Each lane writes its own persistent ID exactly once.
    lane = wp.tid()
    i = ids[lane]
    world = i // width
    sample = packed[lane]
    p = wp.vec3(sample[0], sample[1], sample[2])
    t = sample[3]
    alpha = diffusivity[0]
    rate = cooling[0]
    code = _heat_error(p, t, heat_rate[i], alpha, ambient[0], rate)
    if code != 0:
        wp.atomic_max(errors, world, code)
        output[i] = wp.nan
        return
    # Bins wrap within one world only. A side of at least four ensures
    # 27 distinct bins. Compare real coordinates to reject distant aliases.
    cell = _thermal_cell(p, h)
    h2 = h * h
    degree = float(0.0)
    change = float(0.0)
    count = int(0)
    for neighbor in range(27):
        offset = wp.vec3i(neighbor // 9 - 1, neighbor // 3 % 3 - 1, neighbor % 3 - 1)
        key = _thermal_key(world, cell + offset, side)
        for slot in range(bounds[key, 0], bounds[key, 1]):
            if slot == lane:
                continue
            entry = packed[slot]
            d = p - wp.vec3(entry[0], entry[1], entry[2])
            r2 = wp.dot(d, d)
            if r2 < h2:
                pair = _heat_pair(r2, h2, entry[3] - t, dt, alpha)
                count += 1
                degree += pair[0]
                change += pair[1]
    _write_heat(i, world, count, degree, change, limit, t, heat_rate[i], alpha,
                ambient[0], rate, dt, h2, output, errors)


@wp.kernel(enable_backward=False)
def _build_thermal_neighbor_list(
    grid_id: wp.uint64,
    positions: wp.array(dtype=wp.vec3),
    valid: wp.array(dtype=wp.int32),
    smoothing_length: float,
    max_neighbors: int,
    neighbor_indices: wp.array2d(dtype=wp.int32),
    neighbor_counts: wp.array(dtype=wp.int32),
):
    """Snapshot discrete neighbor topology; gradients use the fixed snapshot."""
    particle_id = wp.tid()
    if valid[particle_id] == 0:
        neighbor_counts[particle_id] = 0
        return
    position = positions[particle_id]
    radius_squared = smoothing_length * smoothing_length
    count = int(0)
    query = wp.hash_grid_query(grid_id, position, smoothing_length)
    for neighbor_id in query:
        if neighbor_id == particle_id:
            continue
        if valid[neighbor_id] == 0:
            continue
        delta = position - positions[neighbor_id]
        if wp.dot(delta, delta) >= radius_squared:
            continue
        if count < max_neighbors:
            neighbor_indices[particle_id, count] = neighbor_id
            count += 1
    neighbor_counts[particle_id] = count


@wp.kernel(enable_backward=False)
def _prepare_thermal_points(source: wp.array(dtype=wp.vec3), points: wp.array(dtype=wp.vec3),
                            valid: wp.array(dtype=wp.int32), errors: wp.array(dtype=wp.int32)):
    i = wp.tid()
    p = source[i]
    if wp.isfinite(p[0]) and wp.isfinite(p[1]) and wp.isfinite(p[2]):
        points[i] = p
        valid[i] = 1
    else:
        points[i] = wp.vec3(0.0)
        valid[i] = 0
        wp.atomic_max(errors,0,1)


@wp.kernel(enable_backward=False)
def _validate_thermal_state(
    positions: wp.array(dtype=wp.vec3),
    temperatures: wp.array(dtype=float), heat: wp.array(dtype=float),
    diffusivity: wp.array(dtype=float), ambient: wp.array(dtype=float), cooling: wp.array(dtype=float),
    indices: wp.array2d(dtype=wp.int32), counts: wp.array(dtype=wp.int32),
    errors: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    p = positions[i]
    if (not wp.isfinite(p[0]) or not wp.isfinite(p[1]) or not wp.isfinite(p[2])
            or not wp.isfinite(temperatures[i]) or not wp.isfinite(heat[i])):
        wp.atomic_max(errors,0,1)
    if (not wp.isfinite(diffusivity[0]) or diffusivity[0] < 0.0
            or not wp.isfinite(ambient[0]) or not wp.isfinite(cooling[0]) or cooling[0] < 0.0):
        wp.atomic_max(errors,0,2)
    count = counts[i]
    if count < 0 or count > indices.shape[1]:
        wp.atomic_max(errors,0,3)
    for j in range(wp.clamp(count,0,indices.shape[1])):
        neighbor = indices[i,j]
        if neighbor < 0 or neighbor >= positions.shape[0]:
            wp.atomic_max(errors,0,3)


@wp.kernel(enable_backward=False)
def _thermal_degree(positions: wp.array(dtype=wp.vec3), indices: wp.array2d(dtype=wp.int32),
                      counts: wp.array(dtype=wp.int32), h: float,
                      degree: wp.array(dtype=float), errors: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if errors[0] != 0:
        return
    for slot in range(counts[i]):
        j = indices[i,slot]
        if i < j:
            delta = positions[i]-positions[j]
            compact = wp.max(0.0,1.0-wp.dot(delta,delta)/(h*h))
            weight = compact*compact*compact
            wp.atomic_add(degree,i,weight)
            wp.atomic_add(degree,j,weight)


@wp.kernel(enable_backward=False)
def _thermal_stability(degree: wp.array(dtype=float), diffusivity: wp.array(dtype=float),
                        cooling: wp.array(dtype=float), h: float, dt: float,
                        errors: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if dt*(degree[i]*diffusivity[0]/(h*h)+cooling[0]) > 1.0+1.e-6:
        wp.atomic_max(errors,0,4)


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
    errors: wp.array(dtype=wp.int32),
):
    particle_id = wp.tid()
    if errors[0] != 0:
        temperature_out[particle_id] = wp.nan
        return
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
        errors: wp.array(dtype=wp.int32),
    ):
        particle_id = wp.tid()
        if errors[0] != 0:
            return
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


class ParticleThermalSolver:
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

    Set dense_worlds to the number of equal-size, contiguous worlds for
    small, forward-only CUDA systems. The total particle_count includes
    all worlds. This evaluates every local pair with linear memory, and
    rejects an exceeded neighbor limit at validate() instead of truncating.
    For larger clouds, stream_worlds uses the same layout with spatial
    hashing. Each scalar substep visits the shared grid without allocating
    a particle_count by max_neighbors table. Both modes are forward-only.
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
        dense_worlds: int | None = None,
        stream_worlds: int | None = None,
    ) -> None:
        self.particle_count = int(particle_count)
        if self.particle_count <= 0:
            raise ValueError("ParticleThermalSolver particle_count must be positive")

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

        self.device = wp.get_device("cuda:0" if device is None else device)
        if dense_worlds is not None and stream_worlds is not None:
            raise ValueError("choose one CUDA runtime for particle heat")
        self.dense_worlds = dense_worlds
        self.stream_worlds = stream_worlds
        self.worlds = dense_worlds if stream_worlds is None else stream_worlds
        if self.worlds is not None:
            if type(self.worlds) is not int or self.worlds <= 0 or self.particle_count % self.worlds:
                raise ValueError("thermal world count must evenly divide particle_count")
            if not self.device.is_cuda:
                raise ValueError("batched particle heat transport requires CUDA")
            if parameter_requires_grad or grid_dim is not None:
                raise ValueError("forward-only CUDA transport does not accept a Tape or grid override")
        self.temperature = wp.array(
            initial,
            dtype=wp.float32,
            device=self.device,
            requires_grad=self.worlds is None,
        )
        self._next_temperature = None if stream_worlds is not None else wp.empty(
            self.particle_count,
            dtype=wp.float32,
            device=self.device,
            requires_grad=self.worlds is None,
        )
        self._temperature_delta = None if self.worlds is not None else wp.empty(
            self.particle_count,
            dtype=wp.float32,
            device=self.device,
            requires_grad=self.worlds is None,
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

        if dense_worlds is not None:
            self.errors = wp.zeros(dense_worlds, dtype=wp.int32, device=self.device)
            return

        if stream_worlds is not None:
            # Capture only device arrays. Warp 1.17 reuses a host descriptor
            # across HashGrid builds of the same precision during graph replay.
            width = self.particle_count // stream_worlds
            self._side = 1 << max(2, int(math.log2(6 * width) / 3))
            bins = stream_worlds * self._side ** 3
            if max(bins, 2 * self.particle_count) >= 2 ** 31:
                raise ValueError("thermal spatial index exceeds 32-bit kernel limits")
            self.errors = wp.zeros(stream_worlds, dtype=wp.int32, device=self.device)
            self._keys = wp.empty(2 * self.particle_count, dtype=int, device=self.device)
            self._ids = wp.empty_like(self._keys)
            self._bounds = wp.empty((bins, 2), dtype=int, device=self.device)
            self._packed = wp.empty(self.particle_count, dtype=wp.vec4, device=self.device)
            return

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
        self.errors = wp.zeros(1,dtype=wp.int32,device=self.device)
        self._degree = wp.zeros(self.particle_count,dtype=float,device=self.device)
        self._neighbor_positions = wp.empty(self.particle_count,dtype=wp.vec3,device=self.device)
        self._position_valid = wp.empty(self.particle_count,dtype=wp.int32,device=self.device)

    def _require_grid(self) -> None:
        if self.worlds is not None:
            raise ValueError("explicit topology and Tape calls require the grid solver")

    def allocate_topology(self) -> ThermalNeighborList:
        """Allocate a neighbor snapshot on the solver device."""
        self._require_grid()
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
        # Preserve the initial-configuration step screen. Truncated directed
        # lists can still give a vertex more incoming edges than max_neighbors;
        # actual symmetric weighted degrees are checked on device as well.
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
        self._require_grid()
        output = self.allocate_topology() if topology is None else topology
        wp.launch(_prepare_thermal_points,dim=self.particle_count,inputs=[positions,
            self._neighbor_positions,self._position_valid,self.errors],device=self.device,record_tape=False)
        self.grid.build(self._neighbor_positions, self.smoothing_length)
        wp.launch(
            _build_thermal_neighbor_list,
            dim=self.particle_count,
            inputs=[
                self.grid.id,
                self._neighbor_positions,
                self._position_valid,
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
        self._require_grid()
        self._validate_positions(positions)
        self._validate_scalar_array("temperature_in", temperature_in)
        source = self.heat_rate if heat_rate is None else heat_rate
        self._validate_scalar_array("heat_rate", source)
        if topology is None:
            topology = self.build_topology(positions)
        if (not isinstance(topology,ThermalNeighborList)
                or topology.indices.dtype != wp.int32
                or topology.indices.shape != (self.particle_count,self.max_neighbors)
                or topology.indices.device != self.device
                or topology.counts.dtype != wp.int32
                or topology.counts.shape != (self.particle_count,)
                or topology.counts.device != self.device):
            raise ValueError("thermal topology must match particle capacity, neighbors and device")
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
        wp.launch(_validate_thermal_state,dim=self.particle_count,inputs=[positions,
            temperature_in,source,self.diffusivity,self.ambient_temperature,self.cooling_rate,
            topology.indices,topology.counts,self.errors],device=self.device,record_tape=False)
        self._degree.zero_()
        wp.launch(_thermal_degree,dim=self.particle_count,inputs=[positions,topology.indices,
            topology.counts,self.smoothing_length,self._degree,self.errors],device=self.device,record_tape=False)
        wp.launch(_thermal_stability,dim=self.particle_count,inputs=[self._degree,self.diffusivity,
            self.cooling_rate,self.smoothing_length,step_dt,self.errors],device=self.device,record_tape=False)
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
            outputs=[temperature_delta,self.errors],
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
            outputs=[temperature_out,self.errors],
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
        if self.worlds is not None:
            self._validate_positions(positions)
            source = self.heat_rate if heat_rate is None else heat_rate
            self._validate_scalar_array("heat_rate", source)
            step_dt = self._validate_dt(float(dt) / substeps)
            width = self.particle_count // self.worlds
            args = [positions, self.temperature, source, self.diffusivity,
                    self.ambient_temperature, self.cooling_rate, width,
                    self.smoothing_length, self.max_neighbors, step_dt]
            kernel, dim = _dense_heat_step, (self.worlds, width)
            if self.stream_worlds is not None:
                n = self.particle_count
                wp.launch(_scatter_thermal_keys, dim=n,
                          inputs=[positions, width, self._side, self.smoothing_length],
                          outputs=[self._keys, self._ids], device=self.device, record_tape=False)
                wp.utils.radix_sort_pairs(self._keys, self._ids, n)
                self._bounds.zero_()
                wp.launch(_thermal_ranges, dim=n, inputs=[
                    self._keys, n, self._bounds, self._ids, positions, self.temperature, self._packed,
                ], device=self.device, record_tape=False)
                stencil = [self._ids, self._bounds, self._side, self._packed, *args[2:]]
                for k in range(substeps):
                    if k:
                        wp.launch(_refresh_temperature, dim=n, inputs=[
                            self._ids, self.temperature, self._packed,
                        ], device=self.device, record_tape=False)
                    wp.launch(_stream_heat_step, dim=n, inputs=stencil,
                              outputs=[self.temperature, self.errors], device=self.device, record_tape=False)
                return self.temperature
            for _ in range(substeps):
                wp.launch(kernel, dim=dim, inputs=args, outputs=[self._next_temperature, self.errors],
                          device=self.device, record_tape=False)
                wp.copy(self.temperature, self._next_temperature)
            return self.temperature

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
            # Keep the public state address fixed across CUDA graph replay.
            # Swapping Python references here records only the first swap.
            wp.copy(self.temperature, self._next_temperature)
        return self.temperature

    def set_temperature(
        self, values: float | Sequence[float] | np.ndarray
    ) -> None:
        """Assign runtime temperatures from host data outside a Tape."""
        array = np.asarray(values, dtype=np.float32)
        if array.ndim == 0:
            if not math.isfinite(float(array)):
                raise ValueError("temperature must be finite")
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

    def validate(self):
        """Export sticky invalid-state/topology/stability status outside stepping."""
        codes = self.errors.numpy()
        if self.worlds is not None:
            failed = np.flatnonzero(codes)
            if len(failed):
                i = failed[0]
                raise ValueError(f"invalid particle thermal world {i}: code {codes[i]}")
            return
        error = int(codes[0])
        if error:
            raise ValueError(f"invalid device particle thermal state/topology/stability: code {error}")
