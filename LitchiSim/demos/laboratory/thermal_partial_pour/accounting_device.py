"""Per-world CUDA accounting for two prefilled cups and their thermal camera.

Stable particle IDs determine provenance. Each world has its own rigid poses,
temperature field, wall history and continuous acceptance interval. Snapshots
are the only host observation boundary.
"""
import math

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.device import cuda_device

from .task import PourAccounting


_PI = wp.constant(wp.float64(math.pi))


@wp.struct
class _Parameters:
    n: int
    source_count: int
    source: int
    destination: int
    bodies: int
    height: wp.float64
    bottom: wp.float64
    r0: wp.float64
    r1: wp.float64
    spill_z: wp.float64
    target: wp.float64
    tolerance: wp.float64
    local_limit: wp.float64
    mean_only: int
    min_received: wp.float64
    min_remaining: wp.float64
    min_retained: wp.float64
    max_spilled: wp.float64
    band: wp.float64
    ambient: wp.float64


@wp.func
def _pose(t: wp.transform):
    q = wp.quatd(wp.transform_get_rotation(t))
    length = wp.length(q)
    if not wp.isfinite(length) or length < wp.float64(1.e-12):
        return wp.transformd(wp.vec3d(0.0), wp.quatd(0.0, 0.0, 0.0, 0.0))
    return wp.transformd(wp.vec3d(wp.transform_get_translation(t)), wp.normalize(q))


@wp.kernel
def _begin(
    cfg: _Parameters, bodies: wp.array[wp.transform], fixed: wp.transformd,
    poses: wp.array2d[wp.transformd], sums: wp.array2d[wp.float64], errors: wp.array[int],
):
    e = wp.tid()
    src = _pose(bodies[e * cfg.bodies + cfg.source])
    dst = fixed
    if cfg.destination >= 0:
        dst = _pose(bodies[e * cfg.bodies + cfg.destination])
    for cup in range(2):
        pose = src
        if cup == 1:
            pose = dst
        if (not wp.isfinite(wp.transform_get_translation(pose))
                or not wp.isfinite(wp.transform_get_rotation(pose))
                or wp.length(wp.transform_get_rotation(pose)) < wp.float64(0.5)):
            errors[e] = 1
        poses[e, cup] = wp.transform_inverse(pose)
    for i in range(10):
        sums[e, i] = wp.float64(0.0)
    sums[e, 10] = wp.float64(1.0e38)
    sums[e, 11] = wp.float64(-1.0e38)


@wp.kernel
def _accumulate(
    cfg: _Parameters, poses: wp.array2d[wp.transformd],
    masses: wp.array[wp.float64], positions: wp.array[wp.vec3], temperatures: wp.array[float],
    sums: wp.array2d[wp.float64], wet: wp.array3d[wp.float64], errors: wp.array[int],
):
    e, j = wp.tid()
    i = e * cfg.n + j
    x = wp.vec3d(positions[i])
    t = wp.float64(temperatures[i])
    if not wp.isfinite(x) or not wp.isfinite(t):
        wp.atomic_max(errors, e, 2)
        return
    mass = masses[j]
    # Columns 0..3 contain source, destination, spilled and airborne
    # particles from the original source. Columns 4..7 use the other origin.
    location = int(3)
    if x[2] <= cfg.spill_z:
        location = 2
    for cup in range(2):
        p = wp.transform_point(poses[e, cup], x)
        z = p[2]
        if z >= cfg.bottom and z <= cfg.height:
            inner = cfg.r0 + (z - cfg.bottom) / (cfg.height - cfg.bottom) * (cfg.r1 - cfg.r0)
            radius = wp.sqrt(p[0] * p[0] + p[1] * p[1])
            if radius <= inner:
                if location < 2:
                    wp.atomic_max(errors, e, 3)
                    return
                location = cup
                if cfg.band > wp.float64(0.0) and (radius >= inner - cfg.band or z <= cfg.bottom + cfg.band):
                    row = wp.min(int(z / cfg.height * wp.float64(8.0)), 7)
                    phi = wp.atan2(p[1], p[0])
                    pi = _PI
                    sector = int(wp.floor((phi + pi) / (wp.float64(2.0) * pi) * wp.float64(12.0))) % 12
                    cell = cup * 96 + row * 12 + sector
                    wp.atomic_add(wet, e, cell, 0, mass)
                    wp.atomic_add(wet, e, cell, 1, mass * t)
    origin = int(j >= cfg.source_count)
    wp.atomic_add(sums, e, origin * 4 + location, mass)
    if location == 1:
        delta = t - cfg.target
        wp.atomic_add(sums, e, 8, mass * delta)
        wp.atomic_add(sums, e, 9, mass * delta * delta)
        wp.atomic_min(sums, e, 10, t)
        wp.atomic_max(sums, e, 11, t)


@wp.kernel
def _hold(
    cfg: _Parameters, sums: wp.array2d[wp.float64], time_s: wp.float64,
    since: wp.array[wp.float64],
):
    e = wp.tid()
    mass = sums[e, 1] + sums[e, 5]
    passed = (mass > wp.float64(0.0) and wp.abs((sums[e, 8] / mass + cfg.target) - cfg.target) <= cfg.tolerance
              and sums[e, 1] >= cfg.min_received and sums[e, 0] >= cfg.min_remaining
              and sums[e, 5] >= cfg.min_retained and sums[e, 2] + sums[e, 6] <= cfg.max_spilled)
    if cfg.mean_only == 0:
        passed = (passed and wp.abs(sums[e, 10] - cfg.target) <= cfg.local_limit
                  and wp.abs(sums[e, 11] - cfg.target) <= cfg.local_limit)
    if passed:
        if since[e] < wp.float64(0.0):
            since[e] = time_s
    else:
        since[e] = wp.float64(-1.0)


@wp.kernel
def _update_wall(
    wet: wp.array3d[wp.float64], ambient: wp.float64, alpha_wet: wp.float64, alpha_dry: wp.float64,
    history: wp.array3d[wp.float64], camera: wp.array3d[float],
):
    e, cell = wp.tid()
    mass = wet[e, cell, 0]
    target = ambient
    alpha = alpha_dry
    if mass > wp.float64(0.0):
        target = wet[e, cell, 1] / mass
        alpha = alpha_wet
    cup = e * 2 + cell // 96
    row = (cell % 96) // 12
    column = cell % 12
    previous = history[cup, row, column]
    updated = previous + alpha * (target - previous)
    history[cup, row, column] = updated
    camera[cup, row, column] = float(updated)


class DevicePourAccounting:
    """World-major input arrays, with the same particle masses and cup geometry in every world."""

    def __init__(self, accounting: PourAccounting, *, device, bodies, source, destination,
                 fixed_pose, wall=None, worlds=1):
        self.device = cuda_device(device)
        if type(worlds) is not int or worlds <= 0:
            raise ValueError("positive integer world count required")
        if not 0 <= source < bodies or not -1 <= destination < bodies or destination == source:
            raise ValueError("invalid cup body indices")
        self.worlds, self.accounting, self.wall = worlds, accounting, wall
        self.n, self.bodies = accounting.masses.size, bodies
        if max(self.n, bodies, 192) * worlds >= 2**31:
            raise ValueError("accounting arrays exceed 32-bit indexing")
        fixed = np.asarray(fixed_pose, dtype=np.float64)
        if fixed.shape != (7,) or not np.isfinite(fixed).all() or np.linalg.norm(fixed[3:]) < 1.e-12:
            raise ValueError("invalid fixed destination pose")
        self.fixed = wp.transformd(wp.vec3d(*fixed[:3]), wp.quatd(*(fixed[3:] / np.linalg.norm(fixed[3:]))))
        g, a = accounting.geometry, accounting.acceptance
        p = self.params = _Parameters()
        p.n, p.source_count = self.n, int(accounting.source_origin.sum())
        p.source, p.destination, p.bodies = source, destination, bodies
        p.height, p.bottom = g.height, g.bottom_thickness
        p.r0, p.r1 = g.inner_radius_bottom, g.inner_radius_top
        p.spill_z, p.target = accounting.spill_height_m, a.target_temperature_c
        p.tolerance, p.local_limit = a.mean_tolerance_c, a.max_local_error_c
        p.mean_only = int(a.temperature_criterion == "mean_only")
        p.min_received, p.max_spilled = a.min_received_mass_kg, a.max_spilled_mass_kg
        p.min_remaining = accounting.initial_source_mass * a.min_source_remaining_fraction
        p.min_retained = accounting.initial_destination_mass * a.min_destination_retained_fraction
        p.band, p.ambient = (wall.band, wall.ambient) if wall is not None else (0., 0.)
        self.time_s = None
        with wp.ScopedDevice(self.device):
            self.masses = wp.array(accounting.masses, dtype=wp.float64)
            self.poses = wp.empty((worlds, 2), dtype=wp.transformd)
            self.sums = wp.empty((worlds, 12), dtype=wp.float64)
            self.errors = wp.zeros(worlds, dtype=int)
            self.since = wp.full(worlds, -1., dtype=wp.float64)
            self.wet = wp.empty((worlds, 192, 2) if wall is not None else (1, 1, 1), dtype=wp.float64)
            if wall is not None:
                if wall.device != self.device or wall.wall_device.shape != (2, 8, 12):
                    raise ValueError("incompatible cup wall observation")
                shape = (2 * worlds, 8, 12)
                self.history = wp.full(shape, wall.ambient, dtype=wp.float64)
                if wall.last_time != 0. or wall._device_history is not None:
                    raise ValueError("a fresh wall observation is required")
                self.camera = wall.wall_device if worlds == 1 else wp.full(shape, wall.ambient, dtype=float)
                # The viewer observes the two cups in world zero. Keep views
                # of the live data in both scalar and batched simulations.
                wall._device_history = self.history[:2]
                wall.wall_device = self.camera[:2]

    def reset(self):
        self.time_s = None
        self.since.fill_(-1.)
        self.errors.zero_()
        if self.wall is not None:
            self.history.fill_(self.wall.ambient)
            self.camera.fill_(self.wall.ambient)
            self.wall.last_time = 0.

    def advance(self, time_s, body_q, positions, temperatures):
        """Enqueue one update. Invalid states latch until explicit validation."""
        t = float(time_s)
        if not math.isfinite(t) or t < 0 or (self.time_s is not None and t < self.time_s):
            raise ValueError("accounting time must be finite, nonnegative and monotonic")
        for value, width, dtype in ((body_q, self.bodies, wp.transform),
                                    (positions, self.n, wp.vec3), (temperatures, self.n, wp.float32)):
            if (value.device != self.device or value.shape != (self.worlds * width,)
                    or value.dtype != dtype or not value.is_contiguous):
                raise ValueError("expected one contiguous CUDA array with matching shape and type")
        dt = t - (self.time_s or 0.)
        if self.wall is not None:
            self.wet.zero_()
        wp.launch(_begin, self.worlds, inputs=[self.params, body_q, self.fixed,
                  self.poses, self.sums, self.errors], device=self.device)
        wp.launch(_accumulate, (self.worlds, self.n), inputs=[
            self.params, self.poses, self.masses, positions, temperatures, self.sums, self.wet, self.errors,
        ], device=self.device)
        wp.launch(_hold, self.worlds, inputs=[self.params, self.sums, t, self.since], device=self.device)
        if self.wall is not None and dt > 0:
            w = self.wall
            wp.launch(_update_wall, (self.worlds, 192), inputs=[
                self.wet, w.ambient, -math.expm1(-dt / w.wet_tau), -math.expm1(-dt / w.dry_tau),
                self.history, self.camera,
            ], device=self.device)
            w.last_time = t
        self.time_s = t

    def validate(self):
        errors = self.errors.numpy()
        if errors.any():
            i = int(np.flatnonzero(errors)[0])
            detail = {1: "invalid pose", 2: "nonfinite particle", 3: "overlapping cup interiors"}
            raise ValueError(f"world {i}: {detail[errors[i]]}")

    def snapshots(self):
        if self.time_s is None:
            raise RuntimeError("advance before requesting a snapshot")
        self.validate()
        target = self.accounting.acceptance.target_temperature_c
        locations = ("source", "destination", "spilled", "in_flight")
        results = []
        for row, start in zip(self.sums.numpy(), self.since.numpy(), strict=True):
            matrix = {name: dict(zip(locations, values.tolist(), strict=True))
                      for name, values in zip(locations[:2], row[:8].reshape(2, 4), strict=True)}
            mass = dict(zip(locations, (row[:4] + row[4:8]).tolist(), strict=True))
            dst = mass["destination"]
            mean = std = spread = error = None
            if dst > 0:
                delta = float(row[8] / dst)
                mean = target + delta
                std = math.sqrt(max(0., float(row[9] / dst) - delta**2))
                spread = float(row[11] - row[10])
                error = float(max(abs(row[10] - target), abs(row[11] - target)))
            result = self.accounting.summarize(self.time_s, mass, matrix, mean, std, spread, error,
                                               None if start < 0 else float(start))
            if all(result["checks"].values()) != (start >= 0):
                raise RuntimeError("device acceptance interval disagrees with the reduced values")
            results.append(result)
        return results
