"""Experimental explicit solid MLS-MPM, implemented entirely with Warp kernels.

Quadratic B-splines and APIC transfer follow the MLS-MPM formulation of Hu et
al. (2018), https://yuanming.taichi.graphics/publication/2018-mlsmpm/ . The
constitutive law here is isotropic quadratic Hencky elasticity with associative
J2 plasticity and linear isotropic hardening. This is a different material law
from Newton's implicit MPM; equal parameters do not imply equal trajectories.

Stress in the transfer is Kirchhoff stress times *reference* particle volume.
``stress`` exposes Cauchy stress. ``plastic_strain`` is equivalent plastic
strain, not volume loss. Inverted, nonfinite, out-of-domain and CFL-violating
states set sticky per-environment status bits and roll back that substep.
Call ``check_status`` at acceptance boundaries. Contact callbacks must also
check this status before accepting their accumulated sensor observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import warp as wp


@dataclass(frozen=True)
class WarpSolidMPMConfig:
    num_envs: int
    particles_per_env: int
    grid_shape: tuple[int, int, int] = (64, 64, 64)
    cell_size: float = 1.0 / 64.0
    dt: float = 0.002
    substeps: int = 512
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    domain_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cfl_limit: float = 0.4
    boundary_cells: int = 3

    def validate(self) -> None:
        for name in ("num_envs", "particles_per_env", "substeps"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if len(self.grid_shape) != 3 or any(
            not isinstance(n, (int, np.integer)) or n < 4 for n in self.grid_shape
        ):
            raise ValueError("grid_shape must contain three integer dimensions >= 4")
        if not isinstance(self.boundary_cells, (int, np.integer)) or not (
            0 <= self.boundary_cells < min(self.grid_shape) // 2
        ):
            raise ValueError("boundary_cells must leave a nonempty grid interior")
        for name in ("cell_size", "dt", "cfl_limit"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.cfl_limit > 1.0:
            raise ValueError("cfl_limit must be <= 1")
        for name in ("gravity", "domain_origin"):
            if np.shape(getattr(self, name)) != (3,) or not np.isfinite(getattr(self, name)).all():
                raise ValueError(f"{name} must be a finite three-vector")
        if self.num_envs * int(np.prod(self.grid_shape)) >= 2**31:
            raise ValueError("flattened grid exceeds int32 indexing")


@wp.func
def bspline_weight(f: float, offset: int) -> float:
    result = 0.5 * (1.5 - f) * (1.5 - f)
    if offset == 1:
        result = 0.75 - (f - 1.0) * (f - 1.0)
    elif offset == 2:
        result = 0.5 * (f - 0.5) * (f - 0.5)
    return result


@wp.func
def _finite_matrix(a: wp.mat33) -> bool:
    valid = True
    for i in range(3):
        for j in range(3):
            valid = valid and wp.isfinite(a[i, j])
    return valid


@wp.func
def _finite_vector(a: wp.vec3) -> bool:
    return wp.isfinite(a[0]) and wp.isfinite(a[1]) and wp.isfinite(a[2])


@wp.func
def hencky_j2_return(
    trial: wp.mat33, alpha: float, young: float, poisson: float, yield0: float, hardening: float,
):
    """Return (elastic F, Kirchhoff stress, equivalent plastic strain, status)."""
    identity = wp.identity(n=3, dtype=float)
    zero = wp.mat33(0.0)
    if not _finite_matrix(trial) or not wp.isfinite(alpha):
        return identity, zero, alpha, int(4)
    if (not wp.isfinite(young) or young <= 0.0 or not wp.isfinite(poisson)
            or poisson <= -1.0 or poisson >= 0.5 or not wp.isfinite(yield0)
            or yield0 < 0.0 or not wp.isfinite(hardening) or hardening < 0.0 or alpha < 0.0):
        return identity, zero, alpha, int(16)
    if wp.determinant(trial) <= 1.0e-12:
        return identity, zero, alpha, int(2)
    u, singular, v = wp.svd3(trial)
    # Warp uses signed SVD. A positive determinant permits two negative signs;
    # absorb those signs in U, after rejecting inverted trial F above.
    for i in range(3):
        if singular[i] < 0.0:
            singular[i] = -singular[i]
            for j in range(3):
                u[j, i] = -u[j, i]
    if (not _finite_vector(singular) or wp.min(singular) < 1.0e-6
            or wp.max(singular) > 1.0e6):
        return identity, zero, alpha, int(2)
    logarithm = wp.vec3(wp.log(singular[0]), wp.log(singular[1]), wp.log(singular[2]))
    trace = logarithm[0] + logarithm[1] + logarithm[2]
    dev = logarithm - wp.vec3(trace / 3.0)
    mu = young / (2.0 * (1.0 + poisson))
    bulk = young / (3.0 * (1.0 - 2.0 * poisson))
    q = wp.sqrt(6.0) * mu * wp.length(dev)
    increment = wp.max(q - yield0 - hardening * alpha, 0.0) / (3.0 * mu + hardening)
    if increment > 0.0 and q > 0.0:
        dev = dev * wp.max(1.0 - 3.0 * mu * increment / q, 0.0)
    returned = dev + wp.vec3(trace / 3.0)
    stretches = wp.vec3(wp.exp(returned[0]), wp.exp(returned[1]), wp.exp(returned[2]))
    elastic = trial
    if increment > 0.0:
        elastic = u * wp.diag(stretches) * wp.transpose(v)
    tau = u * wp.diag(2.0 * mu * dev + wp.vec3(bulk * trace)) * wp.transpose(u)
    if not _finite_matrix(elastic) or not _finite_matrix(tau):
        return identity, zero, alpha, int(4)
    return elastic, tau, alpha + increment, int(0)


@wp.func
def _check_particle(
    x: wp.vec3, velocity: wp.vec3, affine: wp.mat33, elastic: wp.mat33,
    mass: float, volume: float, young: float, poisson: float,
    origin: wp.vec3, dx: float, dt: float, cfl: float, nx: int, ny: int, nz: int,
) -> int:
    if not _finite_vector(x) or not _finite_vector(velocity) or not _finite_matrix(affine) or not _finite_matrix(elastic):
        return 4
    if (not wp.isfinite(mass) or mass <= 0.0 or not wp.isfinite(volume) or volume <= 0.0
            or not wp.isfinite(young) or young <= 0.0 or not wp.isfinite(poisson)
            or poisson <= -1.0 or poisson >= 0.5):
        return 16
    if wp.determinant(elastic) <= 1.0e-12:
        return 2
    xp = (x - origin) / dx
    base = wp.vec3i(wp.int32(wp.floor(xp[0] - 0.5)), wp.int32(wp.floor(xp[1] - 0.5)), wp.int32(wp.floor(xp[2] - 0.5)))
    if base[0] < 0 or base[1] < 0 or base[2] < 0 or base[0] + 2 >= nx or base[1] + 2 >= ny or base[2] + 2 >= nz:
        return 1
    wave = wp.sqrt(young * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson)) * volume / mass)
    affine_norm2 = float(0.0)
    for i in range(3):
        for j in range(3):
            affine_norm2 += affine[i, j] * affine[i, j]
    speed = wp.length(velocity) + 1.5 * wp.sqrt(3.0) * dx * wp.sqrt(affine_norm2)
    if dt * (wave + speed) / dx > cfl:
        return 8
    return 0


@wp.kernel
def _clear_grid(
    indices: wp.array(dtype=int), counts: wp.array(dtype=int), capacity: int,
    mass: wp.array(dtype=float), momentum: wp.array(dtype=wp.vec3), velocity: wp.array(dtype=wp.vec3),
    touched: wp.array(dtype=int),
):
    env, slot = wp.tid()
    if slot < counts[env]:
        node = indices[env * capacity + slot]
        mass[node] = 0.0
        momentum[node] = wp.vec3(0.0)
        velocity[node] = wp.vec3(0.0)
        touched[node] = 0


@wp.kernel
def _p2g(
    x: wp.array(dtype=wp.vec3), velocity: wp.array(dtype=wp.vec3), affine: wp.array(dtype=wp.mat33),
    elastic: wp.array(dtype=wp.mat33), alpha: wp.array(dtype=float), flags: wp.array(dtype=int),
    mass: wp.array(dtype=float), volume: wp.array(dtype=float), young: wp.array(dtype=float),
    poisson: wp.array(dtype=float), yield0: wp.array(dtype=float), hardening: wp.array(dtype=float),
    origins: wp.array(dtype=wp.vec3), grid_mass: wp.array(dtype=float), momentum: wp.array(dtype=wp.vec3),
    touched: wp.array(dtype=int), indices: wp.array(dtype=int), counts: wp.array(dtype=int), capacity: int,
    status: wp.array(dtype=int), n: int, nx: int, ny: int, nz: int, dx: float, dt: float, cfl: float,
):
    p = wp.tid()
    env = p // n
    if flags[p] & 1 == 0 or status[env] != 0:
        return
    result = _check_particle(x[p], velocity[p], affine[p], elastic[p], mass[p], volume[p], young[p], poisson[p], origins[env], dx, dt, cfl, nx, ny, nz)
    if result != 0:
        wp.atomic_or(status, env, result)
        return
    unused_elastic, tau, unused_alpha, result2 = hencky_j2_return(elastic[p], alpha[p], young[p], poisson[p], yield0[p], hardening[p])
    if result2 != 0:
        wp.atomic_or(status, env, result2)
        return
    xp = (x[p] - origins[env]) / dx
    base = wp.vec3i(wp.int32(wp.floor(xp[0] - 0.5)), wp.int32(wp.floor(xp[1] - 0.5)), wp.int32(wp.floor(xp[2] - 0.5)))
    f = xp - wp.vec3(float(base[0]), float(base[1]), float(base[2]))
    transfer = mass[p] * affine[p] - (4.0 * dt * volume[p] / (dx * dx)) * tau
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node = ((env * nx + base[0] + i) * ny + base[1] + j) * nz + base[2] + k
                if wp.atomic_cas(touched, node, 0, 1) == 0:
                    slot = wp.atomic_add(counts, env, 1)
                    indices[env * capacity + slot] = node
                weight = bspline_weight(f[0], i) * bspline_weight(f[1], j) * bspline_weight(f[2], k)
                dpos = dx * (wp.vec3(float(i), float(j), float(k)) - f)
                wp.atomic_add(grid_mass, node, weight * mass[p])
                wp.atomic_add(momentum, node, weight * (mass[p] * velocity[p] + transfer * dpos))


@wp.kernel
def _grid_update(
    indices: wp.array(dtype=int), counts: wp.array(dtype=int), capacity: int,
    mass: wp.array(dtype=float), momentum: wp.array(dtype=wp.vec3), velocity: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int), nx: int, ny: int, nz: int, margin: int, gravity: wp.vec3, dt: float,
):
    env, slot = wp.tid()
    if slot >= counts[env] or status[env] != 0:
        return
    node = indices[env * capacity + slot]
    if mass[node] <= 0.0:
        return
    v = momentum[node] / mass[node] + dt * gravity
    local = node - env * nx * ny * nz
    ijk = wp.vec3i(local // (ny * nz), (local // nz) % ny, local % nz)
    dims = wp.vec3i(nx, ny, nz)
    for axis in range(3):
        if (ijk[axis] < margin and v[axis] < 0.0) or (ijk[axis] >= dims[axis] - margin and v[axis] > 0.0):
            v[axis] = 0.0
    if not _finite_vector(v):
        wp.atomic_or(status, env, 4)
    else:
        velocity[node] = v


@wp.kernel
def _g2p(
    x: wp.array(dtype=wp.vec3), velocity: wp.array(dtype=wp.vec3), affine: wp.array(dtype=wp.mat33),
    elastic: wp.array(dtype=wp.mat33), total: wp.array(dtype=wp.mat33), plastic: wp.array(dtype=wp.mat33),
    stress: wp.array(dtype=wp.mat33), alpha: wp.array(dtype=float), flags: wp.array(dtype=int),
    young: wp.array(dtype=float), poisson: wp.array(dtype=float), yield0: wp.array(dtype=float), hardening: wp.array(dtype=float),
    origins: wp.array(dtype=wp.vec3), grid_velocity: wp.array(dtype=wp.vec3), status: wp.array(dtype=int),
    n: int, nx: int, ny: int, nz: int, dx: float, dt: float,
):
    p = wp.tid()
    env = p // n
    if flags[p] & 1 == 0 or status[env] != 0:
        return
    xp = (x[p] - origins[env]) / dx
    base = wp.vec3i(wp.int32(wp.floor(xp[0] - 0.5)), wp.int32(wp.floor(xp[1] - 0.5)), wp.int32(wp.floor(xp[2] - 0.5)))
    f = xp - wp.vec3(float(base[0]), float(base[1]), float(base[2]))
    v = wp.vec3(0.0)
    c = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node = ((env * nx + base[0] + i) * ny + base[1] + j) * nz + base[2] + k
                weight = bspline_weight(f[0], i) * bspline_weight(f[1], j) * bspline_weight(f[2], k)
                dpos = dx * (wp.vec3(float(i), float(j), float(k)) - f)
                gv = grid_velocity[node]
                v += weight * gv
                c += (4.0 * weight / (dx * dx)) * wp.outer(gv, dpos)
    increment = wp.identity(n=3, dtype=float) + dt * c
    fe, tau, a, result = hencky_j2_return(increment * elastic[p], alpha[p], young[p], poisson[p], yield0[p], hardening[p])
    ft = increment * total[p]
    if result == 0 and (not _finite_matrix(ft) or wp.determinant(ft) <= 1.0e-12):
        result = 2
    if result != 0:
        wp.atomic_or(status, env, result)
        return
    x[p] += dt * v
    velocity[p] = v
    affine[p] = c
    elastic[p] = fe
    total[p] = ft
    plastic[p] = wp.inverse(fe) * ft
    stress[p] = tau / wp.determinant(fe)
    alpha[p] = a


@wp.kernel
def _validate_state(
    x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), c: wp.array(dtype=wp.mat33),
    fe: wp.array(dtype=wp.mat33), total: wp.array(dtype=wp.mat33), plastic: wp.array(dtype=wp.mat33),
    stress: wp.array(dtype=wp.mat33), alpha: wp.array(dtype=float),
    flags: wp.array(dtype=int), m: wp.array(dtype=float), volume: wp.array(dtype=float),
    young: wp.array(dtype=float), poisson: wp.array(dtype=float), origins: wp.array(dtype=wp.vec3), status: wp.array(dtype=int),
    n: int, nx: int, ny: int, nz: int, dx: float, dt: float, cfl: float,
):
    p = wp.tid()
    env = p // n
    if flags[p] & 1 != 0:
        result = _check_particle(x[p], v[p], c[p], fe[p], m[p], volume[p], young[p], poisson[p], origins[env], dx, dt, cfl, nx, ny, nz)
        if result != 0:
            wp.atomic_or(status, env, result)
        if (not _finite_matrix(total[p]) or not _finite_matrix(plastic[p])
                or not _finite_matrix(stress[p]) or not wp.isfinite(alpha[p])):
            wp.atomic_or(status, env, 4)
        elif wp.determinant(total[p]) <= 1.0e-12 or wp.determinant(plastic[p]) <= 1.0e-12 or alpha[p] < 0.0:
            wp.atomic_or(status, env, 2)


@wp.struct
class _ParticleState:
    positions: wp.array(dtype=wp.vec3)
    velocities: wp.array(dtype=wp.vec3)
    elastic_deformation: wp.array(dtype=wp.mat33)
    deformation_gradient: wp.array(dtype=wp.mat33)
    plastic_deformation: wp.array(dtype=wp.mat33)
    apic_affine: wp.array(dtype=wp.mat33)
    stress: wp.array(dtype=wp.mat33)
    plastic_strain: wp.array(dtype=float)


@wp.kernel
def _copy_particle_state(source: _ParticleState, target: _ParticleState,
                         mask: wp.array(dtype=int), masked: int, n: int):
    i = wp.tid()
    if masked == 0 or mask[i // n] != 0:
        target.positions[i] = source.positions[i]
        target.velocities[i] = source.velocities[i]
        target.elastic_deformation[i] = source.elastic_deformation[i]
        target.deformation_gradient[i] = source.deformation_gradient[i]
        target.plastic_deformation[i] = source.plastic_deformation[i]
        target.apic_affine[i] = source.apic_affine[i]
        target.stress[i] = source.stress[i]
        target.plastic_strain[i] = source.plastic_strain[i]


@wp.kernel
def _copy_vectors(source: wp.array(dtype=wp.vec3), target: wp.array(dtype=wp.vec3), mask: wp.array(dtype=int), n: int):
    i = wp.tid()
    if mask[i // n] != 0:
        target[i] = source[i]


@wp.kernel
def _copy_matrices(source: wp.array(dtype=wp.mat33), target: wp.array(dtype=wp.mat33), mask: wp.array(dtype=int), n: int):
    i = wp.tid()
    if mask[i // n] != 0:
        target[i] = source[i]


@wp.kernel
def _copy_floats(source: wp.array(dtype=float), target: wp.array(dtype=float), mask: wp.array(dtype=int), n: int):
    i = wp.tid()
    if mask[i // n] != 0:
        target[i] = source[i]


@wp.kernel
def _copy_ints(source: wp.array(dtype=int), target: wp.array(dtype=int), mask: wp.array(dtype=int), n: int):
    i = wp.tid()
    if mask[i // n] != 0:
        target[i] = source[i]


@wp.kernel
def _mark_reset(ids: wp.array(dtype=int), mask: wp.array(dtype=int)):
    i = wp.tid()
    mask[ids[i]] = 1


@wp.kernel
def _clear_status(mask: wp.array(dtype=int), status: wp.array(dtype=int)):
    i = wp.tid()
    if mask[i] != 0:
        status[i] = 0


class WarpSolidMPM:
    """Fixed-shape batched explicit solid solver with device-resident evolution.

    Callbacks ``callback(solver, dt)`` run after grid update and after G2P.
    They may implement actual scene contact without introducing demo
    dependencies into this module. Callbacks must use the same Warp stream;
    grid callbacks may change grid velocities, particle callbacks may change
    state fields. They must not change materials or active flags. Apply damage
    outside substeps, after checking acceptance with ``check_status``.
    ``state_buffers`` can alias pre-existing Warp state arrays. Mutating these
    arrays externally is supported; invalid states are detected at stepping.
    """

    _state_fields = ("positions", "velocities", "elastic_deformation", "deformation_gradient",
                     "plastic_deformation", "apic_affine", "stress", "plastic_strain")
    _material_fields = ("masses", "rest_volumes", "young_modulus", "poisson_ratio", "yield_stress", "hardening_modulus", "active_flags")

    def __init__(
        self, config: WarpSolidMPMConfig, positions: Any, *, velocities: Any = None,
        masses: Any = 1.0, rest_volumes: Any = 0.001, young_modulus: Any = 1.0e4,
        poisson_ratio: Any = 0.3, yield_stress: Any = 1.0e30, hardening_modulus: Any = 0.0,
        active_flags: Any = None, origins: Any = None, state_buffers: dict | None = None,
        device: Any = "cuda:0",
    ):
        config.validate()
        self.config = config
        self.dt = config.dt
        self.device = wp.get_device(device)
        self.num_particles = config.num_envs * config.particles_per_env
        self.grid_shape = config.grid_shape
        self.cell_size = config.cell_size
        buffers = dict(state_buffers or {})
        unknown = set(buffers) - set(self._state_fields)
        if unknown:
            raise ValueError(f"unknown state_buffers: {sorted(unknown)}")
        self.positions = self._array(buffers.pop("positions", positions), wp.vec3)
        self.velocities = self._array(buffers.pop("velocities", velocities), wp.vec3, default=0.0)
        identity = np.tile(np.eye(3, dtype=np.float32), (self.num_particles, 1, 1))
        for name in ("elastic_deformation", "deformation_gradient", "plastic_deformation"):
            setattr(self, name, self._array(buffers.pop(name, identity), wp.mat33))
        for name in ("apic_affine", "stress"):
            setattr(self, name, self._array(buffers.pop(name, None), wp.mat33, default=0.0))
        self.plastic_strain = self._array(buffers.pop("plastic_strain", None), float, default=0.0)
        for name, value in (("masses", masses), ("rest_volumes", rest_volumes), ("young_modulus", young_modulus),
                            ("poisson_ratio", poisson_ratio), ("yield_stress", yield_stress),
                            ("hardening_modulus", hardening_modulus), ("active_flags", 1 if active_flags is None else active_flags)):
            setattr(self, name, self._array(value, int if name == "active_flags" else float))
        if origins is None:
            origins = np.tile(config.domain_origin, (config.num_envs, 1))
        self.origins = self._array(origins, wp.vec3, count=config.num_envs)
        nodes = config.num_envs * int(np.prod(config.grid_shape))
        self.grid_mass = wp.zeros(nodes, dtype=float, device=self.device)
        self.grid_momentum = wp.zeros(nodes, dtype=wp.vec3, device=self.device)
        self.grid_velocity = wp.zeros(nodes, dtype=wp.vec3, device=self.device)
        self._grid_touched = wp.zeros(nodes, dtype=int, device=self.device)
        self.grid_active_capacity = min(27 * config.particles_per_env, int(np.prod(config.grid_shape)))
        self.grid_active_indices = wp.zeros(config.num_envs * self.grid_active_capacity, dtype=int, device=self.device)
        self.grid_active_counts = wp.zeros(config.num_envs, dtype=int, device=self.device)
        self.status = wp.zeros(config.num_envs, dtype=int, device=self.device)
        self._reset_mask = wp.zeros(config.num_envs, dtype=int, device=self.device)
        self._initial = {name: wp.clone(getattr(self, name)) for name in self._state_fields + self._material_fields}
        self._backup = {name: wp.empty_like(getattr(self, name)) for name in self._state_fields}
        self._current_state = _ParticleState()
        self._backup_state = _ParticleState()
        for name in self._state_fields:
            setattr(self._current_state, name, getattr(self, name))
            setattr(self._backup_state, name, self._backup[name])

    def _array(self, value: Any, dtype: Any, *, default: float | None = None, count: int | None = None):
        count = self.num_particles if count is None else count
        if isinstance(value, wp.array):
            canonical = wp.float32 if dtype is float else wp.int32 if dtype is int else dtype
            if value.dtype != canonical or value.shape != (count,) or value.device != self.device:
                raise ValueError(f"expected {count} contiguous {dtype} values on {self.device}")
            if not value.is_contiguous:
                raise ValueError("state arrays must be contiguous")
            return value
        components = (3,) if dtype == wp.vec3 else (3, 3) if dtype == wp.mat33 else ()
        target_shape = (count,) + components
        if value is None:
            value = default
        data = np.asarray(value, dtype=np.int32 if dtype == int else np.float32)
        if data.ndim == 0:
            data = np.full(target_shape, data.item(), dtype=data.dtype)
        elif data.size == int(np.prod(target_shape)):
            data = data.reshape(target_shape)
        if data.shape != target_shape or not np.isfinite(data).all():
            raise ValueError(f"expected finite array with shape {target_shape}")
        return wp.array(data, dtype=dtype, device=self.device)

    def substep(self, dt: float, grid_callback: Callable | None = None, particle_callback: Callable | None = None) -> None:
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        cfg = self.config
        wp.launch(_copy_particle_state, dim=self.num_particles,
                  inputs=[self._current_state, self._backup_state, self.status, 0, cfg.particles_per_env],
                  device=self.device)
        shape = (cfg.num_envs, self.grid_active_capacity)
        wp.launch(_clear_grid, dim=shape, inputs=[self.grid_active_indices, self.grid_active_counts, self.grid_active_capacity,
                  self.grid_mass, self.grid_momentum, self.grid_velocity, self._grid_touched], device=self.device)
        self.grid_active_counts.zero_()
        wp.launch(_p2g, dim=self.num_particles, inputs=[self.positions, self.velocities, self.apic_affine,
                  self.elastic_deformation, self.plastic_strain, self.active_flags, self.masses, self.rest_volumes,
                  self.young_modulus, self.poisson_ratio, self.yield_stress, self.hardening_modulus, self.origins,
                  self.grid_mass, self.grid_momentum, self._grid_touched, self.grid_active_indices,
                  self.grid_active_counts, self.grid_active_capacity, self.status, cfg.particles_per_env,
                  *cfg.grid_shape, cfg.cell_size, dt, cfg.cfl_limit], device=self.device)
        wp.launch(_grid_update, dim=shape, inputs=[self.grid_active_indices, self.grid_active_counts,
                  self.grid_active_capacity, self.grid_mass, self.grid_momentum, self.grid_velocity, self.status,
                  *cfg.grid_shape, cfg.boundary_cells, wp.vec3(cfg.gravity), dt], device=self.device)
        if grid_callback is not None:
            grid_callback(self, dt)
        wp.launch(_g2p, dim=self.num_particles, inputs=[self.positions, self.velocities, self.apic_affine,
                  self.elastic_deformation, self.deformation_gradient, self.plastic_deformation, self.stress,
                  self.plastic_strain, self.active_flags, self.young_modulus, self.poisson_ratio, self.yield_stress,
                  self.hardening_modulus, self.origins, self.grid_velocity, self.status, cfg.particles_per_env,
                  *cfg.grid_shape, cfg.cell_size, dt], device=self.device)
        if particle_callback is not None:
            particle_callback(self, dt)
        wp.launch(_validate_state, dim=self.num_particles, inputs=[self.positions, self.velocities, self.apic_affine,
                  self.elastic_deformation, self.deformation_gradient, self.plastic_deformation, self.stress,
                  self.plastic_strain, self.active_flags, self.masses, self.rest_volumes, self.young_modulus,
                  self.poisson_ratio, self.origins, self.status, cfg.particles_per_env, *cfg.grid_shape,
                  cfg.cell_size, dt, cfg.cfl_limit], device=self.device)
        wp.launch(_copy_particle_state, dim=self.num_particles,
                  inputs=[self._backup_state, self._current_state, self.status, 1, cfg.particles_per_env],
                  device=self.device)

    def step(self) -> None:
        for _ in range(self.config.substeps):
            self.substep(self.config.dt / self.config.substeps)

    def check_status(self) -> None:
        statuses = self.status.numpy()
        if np.any(statuses):
            failures = {int(i): int(v) for i, v in enumerate(statuses) if v}
            raise RuntimeError(f"WarpSolidMPM failed: {failures}; bits: 1=domain, 2=deformation, 4=nonfinite, 8=CFL, 16=material")

    def _masked_copy(self, source: dict, mask: wp.array) -> None:
        kernels = {wp.vec3: _copy_vectors, wp.mat33: _copy_matrices, wp.float32: _copy_floats, wp.int32: _copy_ints}
        for name, array in source.items():
            wp.launch(kernels[array.dtype], dim=self.num_particles,
                      inputs=[array, getattr(self, name), mask, self.config.particles_per_env], device=self.device)

    def reset(self, env_ids: Any = None) -> None:
        ids = np.arange(self.config.num_envs, dtype=np.int32) if env_ids is None else np.asarray(env_ids, dtype=np.int32).reshape(-1)
        if np.any(ids < 0) or np.any(ids >= self.config.num_envs):
            raise ValueError("reset environment index out of range")
        self._reset_mask.zero_()
        if ids.size:
            device_ids = wp.array(ids, dtype=int, device=self.device)
            wp.launch(_mark_reset, dim=ids.size, inputs=[device_ids, self._reset_mask], device=self.device)
            self._masked_copy(self._initial, self._reset_mask)
            wp.launch(_clear_status, dim=self.config.num_envs, inputs=[self._reset_mask, self.status], device=self.device)

    def state_torch(self) -> dict:
        """Zero-copy flat Torch views. No synchronization or acceptance check."""
        return {name: wp.to_torch(getattr(self, name)) for name in self._state_fields + self._material_fields}
