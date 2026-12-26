"""Resident FP64 surface film, one independent grid and finite pad per environment.

Every cell owns its +x and +y faces. Each face uses one donor limiter for both
water and pigment. A second reduction shares remaining capacity among floor
cells that touch the same pad element. No atomics target another environment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp

from .device import cuda_device

F = wp.float64
ZERO = wp.constant(F(0.0))
ONE = wp.constant(F(1.0))
HALF = wp.constant(F(0.5))
EPS = wp.constant(F(1.0e-30))


@wp.struct
class _Grid:
    cols: int
    rows: int
    nx: int
    ny: int
    dx: F
    dy: F
    x0: F
    y0: F
    area: F
    width: F
    length: F
    viscous: F
    scale: F
    entrain: F
    pressure_scale: F
    uptake: F
    scrub: F


@wp.struct
class _Fields:
    h: wp.array2d(dtype=F)
    pigment: wp.array2d(dtype=F)
    load: wp.array2d(dtype=F)
    dirt_load: wp.array2d(dtype=F)
    capacity: wp.array(dtype=F)
    cell: wp.array2d(dtype=int)
    entrainment: wp.array2d(dtype=F)
    uptake: wp.array2d(dtype=wp.vec2d)
    fx: wp.array2d(dtype=F)
    fy: wp.array2d(dtype=F)
    limiter: wp.array2d(dtype=F)
    concentration: wp.array2d(dtype=F)
    requested: wp.array2d(dtype=F)
    invalid: wp.array(dtype=int)


@wp.kernel
def _prepare_pad(
    g: _Grid,
    s: _Fields,
    forces: wp.array2d(dtype=F),
    velocity: wp.array(dtype=wp.vec3d),
    dt: F,
    absorb: bool,
):
    # Every floor sample mapped to c sees the same pressure and pre-uptake
    # saturation. Freeze both factors until all requests have shared capacity.
    e, c = wp.tid()
    pressure = wp.max(forces[e, c] / g.scale, ZERO)
    w = ONE - wp.exp(-pressure / g.pressure_scale)
    s.entrainment[e, c] = w * g.entrain
    factors = wp.vec2d(ZERO, ZERO)
    if absorb and w > ZERO:
        v = velocity[e]
        speed = wp.sqrt(v[0] * v[0] + v[1] * v[1])
        rate = (g.uptake + g.scrub * speed) * w
        saturation = s.load[e, c] / wp.max(s.capacity[c], EPS)
        factors = wp.vec2d(ONE - wp.exp(-rate * dt), wp.max(ZERO, ONE - saturation))
    s.uptake[e, c] = factors
    s.requested[e, c] = ZERO


@wp.kernel
def _contact(
    g: _Grid,
    s: _Fields,
    positions: wp.array(dtype=wp.vec3d),
    rotations: wp.array(dtype=wp.mat33d),
):
    e, i = wp.tid()
    p = positions[e]
    r = rotations[e]
    x = g.x0 + (F(i % g.cols) + HALF) * g.dx - p[0]
    y = g.y0 + (F(i // g.cols) + HALF) * g.dy - p[1]
    qx = x * r[0, 0] + y * r[1, 0] - p[2] * r[2, 0]
    qy = x * r[0, 1] + y * r[1, 1] - p[2] * r[2, 1]
    key = wp.int32(-1)
    if wp.abs(qx) < g.width * HALF and wp.abs(qy) < g.length * HALF:
        ix = wp.min(int((qx + g.width * HALF) / (g.width / F(g.nx))), g.nx - 1)
        iy = wp.min(int((qy + g.length * HALF) / (g.length / F(g.ny))), g.ny - 1)
        key = ix * g.ny + iy
    s.cell[e, i] = key


@wp.func
def _entrainment(s: _Fields, e: int, i: int):
    c = s.cell[e, i]
    if c >= 0:
        return s.entrainment[e, c]
    return ZERO


@wp.func
def face_flux(h0: F, h1: F, u: F, coefficient: F, ds: F, dt: F):
    """Signed film thickness transferred across one face in dt."""
    h = HALF * (h0 + h1)
    donor = wp.where(u >= ZERO, h0, h1)
    return (u * donor - coefficient * h * h * h * (h1 - h0) / ds) * dt / ds


@wp.kernel
def _flux(g: _Grid, s: _Fields, velocity: wp.array(dtype=wp.vec3d), dt: F):
    e, i = wp.tid()
    h = s.h[e, i]
    nx = i % g.cols + 1 < g.cols
    ny = i + g.cols < g.cols * g.rows
    right = F(0.0)
    top = F(0.0)
    if nx:
        right = s.h[e, i + 1]
    if ny:
        top = s.h[e, i + g.cols]
    if h == ZERO and right == ZERO and top == ZERO:
        s.fx[e, i] = ZERO
        s.fy[e, i] = ZERO
        return
    a = _entrainment(s, e, i)
    v = velocity[e]
    fx = F(0.0)
    fy = F(0.0)
    if nx:
        u = HALF * (a + _entrainment(s, e, i + 1)) * v[0]
        fx = face_flux(h, right, u, g.viscous, g.dx, dt)
    if ny:
        u = HALF * (a + _entrainment(s, e, i + g.cols)) * v[1]
        fy = face_flux(h, top, u, g.viscous, g.dy, dt)
    s.fx[e, i] = fx
    s.fy[e, i] = fy


@wp.kernel
def _limit(g: _Grid, s: _Fields):
    e, i = wp.tid()
    h = s.h[e, i]
    if h == ZERO:
        # A dry donor sends nothing. It can still receive either field.
        s.concentration[e, i] = ZERO
        s.limiter[e, i] = ZERO
        return
    out = wp.max(s.fx[e, i], ZERO) + wp.max(s.fy[e, i], ZERO)
    if i % g.cols > 0:
        out += wp.max(-s.fx[e, i - 1], ZERO)
    if i >= g.cols:
        out += wp.max(-s.fy[e, i - g.cols], ZERO)
    # Snapshot the only neighbor quantity needed by transport. Both
    # conserved fields can then be updated in place without read/write races.
    s.concentration[e, i] = s.pigment[e, i] / wp.max(h, EPS)
    limit = F(1.0)
    if h < wp.max(out, EPS):
        limit = h / wp.max(out, EPS)
    s.limiter[e, i] = limit


@wp.func
def _transfer(s: _Fields, e: int, i: int, j: int, f: F):
    donor = wp.where(f >= ZERO, i, j)
    water = f * s.limiter[e, donor]
    return water, water * s.concentration[e, donor]


@wp.func
def _desired(s: _Fields, e: int, c: int, water: F):
    factors = s.uptake[e, c]
    return water * factors[0] * factors[1]


@wp.kernel
def _transport(g: _Grid, s: _Fields, absorb: bool):
    e, i = wp.tid()
    dh = F(0.0)
    dp = F(0.0)
    if i % g.cols + 1 < g.cols:
        fx, px = _transfer(s, e, i, i + 1, s.fx[e, i])
        dh -= fx
        dp -= px
    if i % g.cols > 0:
        fx, px = _transfer(s, e, i - 1, i, s.fx[e, i - 1])
        dh += fx
        dp += px
    if i + g.cols < g.cols * g.rows:
        fy, py = _transfer(s, e, i, i + g.cols, s.fy[e, i])
        dh -= fy
        dp -= py
    if i >= g.cols:
        fy, py = _transfer(s, e, i - g.cols, i, s.fy[e, i - g.cols])
        dh += fy
        dp += py
    water = wp.max(s.h[e, i] + dh, ZERO)
    pigment = wp.max(s.pigment[e, i] + dp, ZERO)
    cell = s.cell[e, i]
    if absorb and cell >= 0 and water > ZERO:
        desired = _desired(s, e, cell, water)
        if desired > ZERO:
            wp.atomic_add(s.requested, e, cell, desired * g.area)
    s.h[e, i] = water
    s.pigment[e, i] = pigment


@wp.kernel
def _capacity(s: _Fields):
    e, c = wp.tid()
    s.requested[e, c] = wp.min(
        ONE, wp.max(ZERO, s.capacity[c] - s.load[e, c]) / wp.max(s.requested[e, c], EPS)
    )


@wp.kernel
def _finish(g: _Grid, s: _Fields, partial: wp.array2d(dtype=wp.vec2d)):
    e, j = wp.tid()
    sums = wp.vec2d(ZERO, ZERO)
    for i in range(j, s.h.shape[1], partial.shape[1]):
        water = s.h[e, i]
        pigment = s.pigment[e, i]
        c = s.cell[e, i]
        if c >= 0 and water > ZERO:
            # No live pad load is read here. Only the capacity-limited transfer
            # touches the cloth. Accumulate totals from the same registers.
            amount = _desired(s, e, c, water) * s.requested[e, c]
            if amount > ZERO:
                dirt = pigment * (amount / wp.max(water, EPS))
                water -= amount
                pigment -= dirt
                wp.atomic_add(s.load, e, c, amount * g.area)
                wp.atomic_add(s.dirt_load, e, c, dirt * g.area)
                s.h[e, i] = water
                s.pigment[e, i] = pigment
        if not wp.isfinite(water) or not wp.isfinite(pigment) or water < F(-1.0e-12) or pigment < F(-1.0e-12):
            wp.atomic_max(s.invalid, e, 1)
        sums += wp.vec2d(water, pigment)
    partial[e, j] = sums


@wp.kernel
def _balance(
    g: _Grid,
    s: _Fields,
    partial: wp.array2d(dtype=wp.vec2d),
    initial: wp.vec2d,
    errors: wp.array2d(dtype=F),
):
    e = wp.tid()
    total = wp.vec2d(ZERO, ZERO)
    for i in range(partial.shape[1]):
        total += partial[e, i]
    total *= g.area
    for c in range(s.load.shape[1]):
        if s.load[e, c] > s.capacity[c] + F(1.0e-12):
            wp.atomic_max(s.invalid, e, 2)
        total += wp.vec2d(s.load[e, c], s.dirt_load[e, c])
    for k in range(2):
        errors[e, k] = wp.max(errors[e, k], wp.abs(total[k] - initial[k]))
        if not wp.isfinite(total[k]):
            wp.atomic_max(s.invalid, e, 3)


@wp.kernel
def _seed(
    s: _Fields,
    depth: wp.array(dtype=F),
    pigment: wp.array(dtype=F),
    pad: wp.array(dtype=F),
    dirt: wp.array(dtype=F),
):
    e, i = wp.tid()
    if i < s.h.shape[1]:
        s.h[e, i] = depth[i]
        s.pigment[e, i] = pigment[i]
    if i < s.load.shape[1]:
        s.load[e, i] = pad[i]
        s.dirt_load[e, i] = dirt[i]


@dataclass(frozen=True)
class PadInputs:
    """One pose, one force per pad element, and one velocity per world."""

    positions: wp.array
    rotations: wp.array
    forces: wp.array
    velocities: wp.array

    @classmethod
    def from_numpy(cls, positions, rotations, forces, velocities, *, device):
        values = [np.asarray(x, dtype=np.float64) for x in (positions, rotations, forces, velocities)]
        if not all(np.isfinite(x).all() for x in values):
            raise ValueError("nonfinite pad input")
        return cls(
            *(
                wp.array(v, dtype=dtype, device=device)
                for v, dtype in zip(values, (wp.vec3d, wp.mat33d, F, wp.vec3d), strict=True)
            )
        )


class FilmBatch:
    """Persistent, independent copies of a SurfaceFilm prototype on CUDA.

    Device buffers are indexed [environment, row * cols + column] or
    [environment, pad_cell]. step() queues work without a host readback.
    Call validate() at an observation boundary to check all previous steps.
    """

    def __init__(self, film, num_envs, *, device):
        if isinstance(num_envs, bool) or not isinstance(num_envs, (int, np.integer)) or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        self.device = cuda_device(device)
        self.num_envs = int(num_envs)
        self.shape = film.h.shape
        self.floor_dim = (self.num_envs, film.rows * film.cols)
        self.pad_dim = (self.num_envs, film.cells)
        self.partial_dim = (self.num_envs, min(256, self.floor_dim[1]))
        self.grid = g = _Grid()
        for name in ("rows", "cols", "nx", "ny", "x0", "y0", "dx", "dy", "area", "width", "length"):
            setattr(g, name, getattr(film, name))
        spec = film.spec
        g.viscous = float(spec["density_kg_m3"]) * 9.81 / (3 * float(spec["viscosity_Pa_s"]))
        g.scale = film.width * film.length / film.cells
        g.entrain = float(spec["entrainment"])
        g.pressure_scale = float(spec["pressure_scale_Pa"])
        g.uptake = float(spec["uptake_s_inv"])
        g.scrub = float(spec["scrub_m_inv"])
        self.fields = s = _Fields()
        for name in ("h", "pigment", "concentration", "limiter", "fx", "fy"):
            setattr(s, name, wp.empty(self.floor_dim, dtype=F, device=self.device))
        s.cell = wp.empty(self.floor_dim, dtype=int, device=self.device)
        s.uptake = wp.empty(self.pad_dim, dtype=wp.vec2d, device=self.device)
        for name in ("load", "dirt_load", "requested", "entrainment"):
            setattr(s, name, wp.empty(self.pad_dim, dtype=F, device=self.device))
        s.capacity = wp.array(film.capacity, dtype=F, device=self.device)
        s.invalid = wp.zeros(self.num_envs, dtype=int, device=self.device)
        self.partial = wp.empty(self.partial_dim, dtype=wp.vec2d, device=self.device)
        self.errors = wp.zeros((self.num_envs, 2), dtype=F, device=self.device)
        self.initial = wp.vec2d(film.water_total(), film.dirt_total())
        self.seed = [
            wp.array(x.ravel(), dtype=F, device=self.device)
            for x in (film.h, film.pigment, film.load, film.dirt_load)
        ]
        self.reset()

    def reset(self):
        self.fields.invalid.zero_()
        self.errors.zero_()
        wp.launch(
            _seed,
            dim=(self.num_envs, max(self.floor_dim[1], self.pad_dim[1])),
            inputs=[self.fields, *self.seed],
            device=self.device,
        )

    def step(self, dt, inputs: PadInputs, *, absorption=True):
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("positive finite film timestep is required")
        p, r, f, v = inputs.positions, inputs.rotations, inputs.forces, inputs.velocities
        for arr, dtype, dim in (
            (p, wp.vec3d, (self.num_envs,)),
            (r, wp.mat33d, (self.num_envs,)),
            (f, F, self.pad_dim),
            (v, wp.vec3d, (self.num_envs,)),
        ):
            if arr.device != self.device or arr.dtype != dtype or arr.shape != dim:
                raise ValueError(f"pad input must be {dtype} {dim} on {self.device}")
        g, s = self.grid, self.fields
        launch = wp.launch
        launch(_prepare_pad, self.pad_dim, inputs=[g, s, f, v, dt, absorption], device=self.device)
        launch(_contact, self.floor_dim, inputs=[g, s, p, r], device=self.device)
        launch(_flux, self.floor_dim, inputs=[g, s, v, dt], device=self.device)
        launch(_limit, self.floor_dim, inputs=[g, s], device=self.device)
        launch(_transport, self.floor_dim, inputs=[g, s, absorption], device=self.device)
        if absorption:
            launch(_capacity, self.pad_dim, inputs=[s], device=self.device)
        launch(_finish, self.partial_dim, inputs=[g, s, self.partial], device=self.device)
        launch(
            _balance,
            self.num_envs,
            inputs=[g, s, self.partial, self.initial, self.errors],
            device=self.device,
        )

    def validate(self):
        flags = self.fields.invalid.numpy()
        if flags.any():
            raise RuntimeError(
                f"invalid surface film or pad capacity in world {int(np.flatnonzero(flags)[0])}"
            )
        return self.errors.numpy()

    def read_environment(self, index):
        """Transfer one world at an observation boundary."""
        if not 0 <= index < self.num_envs:
            raise IndexError("invalid film world")
        out = {}
        for key in ("h", "pigment", "load", "dirt_load"):
            a = getattr(self.fields, key)[index : index + 1].numpy()[0]
            out[key] = a.reshape(self.shape) if key in ("h", "pigment") else a
        return out
