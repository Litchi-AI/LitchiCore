"""What the chalk and ink fields share: the face grid and felt structs, the Warp helpers of their kernels, the felt
tables' common noise and ``FieldBase`` (allocation, the kernels' footprint, pose paths, stroke resampling, the felt's
reset). Each medium's kernels and state are in chalk.py and ink.py.
"""

from typing import Any

import numpy as np
import warp as wp


@wp.struct
class Grid:
    origin: wp.vec3  # world point of (u, v) = (0, 0)
    eu: wp.vec3
    ev: wp.vec3
    u_min: float
    v_max: float
    res: float  # m per pixel
    rows: int
    cols: int


@wp.struct
class Felt:
    nx: int
    ny: int
    dx: float  # m, cell pitch along the short side (eraser x)
    dy: float  # m, along the long side (eraser y)
    table_step: float  # m between samples of the long-side tables
    table_n: int
    fres: float  # m per pixel of the felt face's maps (chalk S; ink Sd, Sw)
    fnx: int  # map columns (along x)
    fny: int  # map rows (along y)


@wp.func
def smoothstep(e0: float, e1: float, x: float):
    t = wp.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@wp.func
def ramp_int(e: float, d: float):
    """Integral of smoothstep(0, e, t) over t in [0, d] (0 for d <= 0)."""
    if d <= 0.0:
        return 0.0
    if d >= e:
        return 0.5 * e + (d - e)
    s = d / e
    return e * s * s * s * (1.0 - 0.5 * s)


@wp.func
def ramp_avg(e: float, d0: float, d1: float):
    """Mean of smoothstep(0, e, t) as t goes from d0 to d1."""
    if wp.abs(d1 - d0) < 1.0e-7:
        return smoothstep(0.0, e, d1)
    return (ramp_int(e, d1) - ramp_int(e, d0)) / (d1 - d0)


@wp.func
def lattice(seed: int, x: int, y: int):
    return wp.randf(wp.rand_init(seed, x + y * 100003))


@wp.func
def value_noise(seed: int, x: float, y: float):
    xi = int(wp.floor(x))
    yi = int(wp.floor(y))
    tx = smoothstep(0.0, 1.0, x - float(xi))
    ty = smoothstep(0.0, 1.0, y - float(yi))
    a = wp.lerp(lattice(seed, xi, yi), lattice(seed, xi + 1, yi), tx)
    b = wp.lerp(lattice(seed, xi, yi + 1), lattice(seed, xi + 1, yi + 1), tx)
    return wp.lerp(a, b, ty)


@wp.func
def felt_map(smap: wp.array2d(dtype=Any), felt: Felt, xl: float, yl: float):
    """A felt-face map at a felt point: bilinear."""
    fx = wp.clamp((xl + 0.5 * float(felt.nx) * felt.dx) / felt.fres - 0.5, 0.0, float(felt.fnx - 1))
    fy = wp.clamp((yl + 0.5 * float(felt.ny) * felt.dy) / felt.fres - 0.5, 0.0, float(felt.fny - 1))
    i0 = int(fx)
    j0 = int(fy)
    i1 = wp.min(i0 + 1, felt.fnx - 1)
    j1 = wp.min(j0 + 1, felt.fny - 1)
    tx = fx - float(i0)
    ty = fy - float(j0)
    s = (1.0 - tx) * (1.0 - ty) * smap[j0, i0] + tx * (1.0 - ty) * smap[j0, i1]
    return s + (1.0 - tx) * ty * smap[j1, i0] + tx * ty * smap[j1, i1]


@wp.func
def cell_value(values: wp.array(dtype=Any), felt: Felt, xl: float, yl: float):
    """A per-cell value at a felt point: bilinear between cell centres, clamped to the outer cells (a per-cell
    step, sampled once per tick, would alias into lines across the motion)."""
    fx = wp.clamp((xl + 0.5 * float(felt.nx) * felt.dx) / felt.dx - 0.5, 0.0, float(felt.nx - 1))
    fy = wp.clamp((yl + 0.5 * float(felt.ny) * felt.dy) / felt.dy - 0.5, 0.0, float(felt.ny - 1))
    a0 = int(fx)
    b0 = int(fy)
    a1 = wp.min(a0 + 1, felt.nx - 1)
    b1 = wp.min(b0 + 1, felt.ny - 1)
    tx = fx - float(a0)
    ty = fy - float(b0)
    f = (1.0 - tx) * (1.0 - ty) * values[a0 * felt.ny + b0] + tx * (1.0 - ty) * values[a1 * felt.ny + b0]
    return f + (1.0 - tx) * ty * values[a0 * felt.ny + b1] + tx * ty * values[a1 * felt.ny + b1]


@wp.func
def map_cell(felt: Felt, j: int, i: int):
    a = wp.clamp(int((float(i) + 0.5) * felt.fres / felt.dx), 0, felt.nx - 1)
    b = wp.clamp(int((float(j) + 0.5) * felt.fres / felt.dy), 0, felt.ny - 1)
    return a * felt.ny + b


# ----------------------------------------------------------------------------- felt tables
def smooth_noise(rng, n, scale, octaves=2):
    """1-D noise of n samples, correlation length ``scale`` samples, zero mean, unit-ish std."""
    out = np.zeros(n)
    for o in range(octaves):
        step = max(scale / 2**o, 1.0)
        knots = rng.standard_normal(int(n / step) + 3)
        x = np.arange(n) / step
        i = np.floor(x).astype(int)
        t = x - i
        t = t * t * (3 - 2 * t)
        out += (knots[i] * (1 - t) + knots[i + 1] * t) / 2**o
    return out / max(out.std(), 1e-9)


def fibres(rng, n, mm):
    """0.3-1.5 mm noise along the felt (``mm`` table samples per mm): lines 0.5-1 mm apart."""
    x = smooth_noise(rng, n, 0.3 * mm, 1)
    x -= np.convolve(x, np.ones(int(1.5 * mm)) / int(1.5 * mm), mode="same")
    return x / max(x.std(), 1e-9)


def grooves(rng, n, mm, count, depth):
    """The efficiency along the felt with ``count`` worn grooves, each of which leaves a line behind."""
    eta = np.ones(n)
    for centre in rng.uniform(0.1, 0.9, int(count)) * n:
        eta *= 1 - depth * np.exp(-0.5 * ((np.arange(n) - centre) / (0.6 * mm)) ** 2)
    return eta


def pair(rng, n, mm, amp, scale, octaves=2):
    """Two patterns (a, b) of ``scale`` mm noise: the kernels turn between them as the felt travels."""
    return [amp * smooth_noise(rng, n, scale * mm, octaves) for _ in "ab"]


# ----------------------------------------------------------------------------- the field
class FieldBase:
    """A medium's field over a window of the face and one eraser's felt, on the GPU.

    grid: dict(res, rows, cols, u_min, v_max) and the face frame (origin, eu, ev) in the world. felt: dict(nx, ny,
    width, length). params: the kernels' ``Params`` over the medium's PARAMS. dt: s per online tick (the stop
    thresholds). The field's own noise is always seed 0: the config's seed varies the writing and the old board.
    A medium sets PARAMS, Params, TEXTURE, TABLES (its felt tables, in the wipe kernel's order), TRANSIENT (what
    reset_felt clears), WIPED, TAKES_UP and dry_every (scene.py), ``tables(rng, texture)``, ``rim_mm()``,
    ``wipe_tick``, ``material()`` and ``means(L)``.
    """

    seed = 0

    def __init__(self, grid, frame, felt, params=None, device="cuda:0"):
        self.device = device
        g = self.grid = Grid()
        origin, eu, ev = (np.asarray(x, float) for x in frame)
        g.origin, g.eu, g.ev = wp.vec3(*origin), wp.vec3(*eu), wp.vec3(*ev)
        g.u_min, g.v_max, g.res = float(grid["u_min"]), float(grid["v_max"]), float(grid["res"])
        g.rows, g.cols = int(grid["rows"]), int(grid["cols"])
        self.shape = (g.rows, g.cols)
        self.params = dict(self.PARAMS, **(params or {}))
        f = self.felt = Felt()
        f.nx, f.ny = int(felt["nx"]), int(felt["ny"])
        f.dx, f.dy = felt["width"] / f.nx, felt["length"] / f.ny
        f.table_step = 0.0001
        f.table_n = int(np.ceil(felt["length"] / f.table_step))
        f.fres = 0.0005
        f.fnx, f.fny = int(round(felt["width"] / f.fres)), int(round(felt["length"] / f.fres))
        self.cells = f.nx * f.ny
        p = self.prm = self.Params()
        for key, value in self.params.items():
            setattr(p, key, float(value))
        self.force, self.force_prev = self.zeros(self.cells), self.zeros(self.cells)
        self.dirty = self.zeros(1, dtype=wp.int32)  # set by the kernels that change the board
        # The footprint launch: a square around the eraser centre holding the felt at any yaw and its rims.
        reach = np.hypot(f.nx * f.dx, f.ny * f.dy) / 2 + self.rim_mm() * 1e-3 + 2 * g.res
        self.half = int(np.ceil(reach / g.res))

    def zeros(self, *shape, dtype=float):
        return wp.zeros(shape, dtype=dtype, device=self.device)

    def take_dirty(self):
        """Whether the board changed since the last call."""
        changed = bool(self.dirty.numpy()[0])
        self.dirty.zero_()
        return changed

    def felt_texture(self, seed, texture=None):
        """Another felt's tables, in place (the old board's erasers); ``texture`` overrides TEXTURE values."""
        self._set_tables(self.tables(np.random.default_rng(seed), dict(self.TEXTURE, **(texture or {}))))

    def _set_tables(self, tables):
        for key, value in tables.items():
            value = np.asarray(value, np.float32)
            if hasattr(self, key):
                getattr(self, key).assign(value)
            else:
                setattr(self, key, wp.array(value, dtype=float, device=self.device))

    def _resample(self, pts):
        """A stroke's polyline as tip contacts every quarter pixel: (arc length at its points, at the contacts,
        the contacts' u, v and unit tangents)."""
        res = self.grid.res
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        t = np.linspace(0.0, s[-1], max(int(s[-1] / (res / 4)), 2))
        uv = np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)
        tangent = np.gradient(uv, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        return s, t, uv, tangent

    def _reach(self, uv, half):
        """The (row, column) ranges (lo, hi) a stroke's stamps of ``half`` pixels reached."""
        g = self.grid
        lo = np.floor([(g.v_max - uv[:, 1].max()) / g.res - half, (uv[:, 0].min() - g.u_min) / g.res - half]).astype(int)
        hi = np.ceil([(g.v_max - uv[:, 1].min()) / g.res + half, (uv[:, 0].max() - g.u_min) / g.res + half]).astype(int)
        return lo, hi

    def wipe_path(self, poses, forces):
        """Offline wiping along a pose path: poses (n, 7) eraser body poses (xyz, xyzw), forces (cells,) N. One step
        per pose; the slip is the pose-to-pose motion. At the end the felt stops (what its edges push drops) and
        lifts."""
        poses = wp.array(np.asarray(poses, np.float32), dtype=wp.transform, device=self.device)
        self.force.assign(np.asarray(forces, np.float32))
        for k in range(1, poses.shape[0]):
            self.wipe_tick(poses, k, poses, k - 1)
        last = poses.shape[0] - 1
        self.wipe_tick(poses, last, poses, last, drop_all=1)
        self.wipe_tick(poses, last, poses, last)  # lays what dropped
        self.bow.zero_()

    def reset_felt(self):
        """Clear the felt's transient state (sums, what its edges push, the motion state)."""
        for name in self.TRANSIENT:
            getattr(self, name).zero_()
