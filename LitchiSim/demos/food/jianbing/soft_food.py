"""Deformable chopped food, free spoon contact and a cooking egg surface."""

import numpy as np
import warp as wp

from litchisim.engine.backend.custom import shallow_water as sw
from litchisim.engine.backend.custom.fiber_batch import tensile_bond
from litchisim.engine.backend.custom.thin_film_vbd.adaptive import (
    add_air_drag,
    vertex_vector_area,
)

from .batter import RHO
from .cuttings import SHAPES

wp.set_module_options({"enable_backward": False})


@wp.struct
class Network:
    x: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    rest: wp.array(dtype=wp.vec3)
    error: wp.array(dtype=wp.vec3)
    force: wp.array(dtype=wp.vec3)
    r: wp.array(dtype=float)
    skin: wp.array(dtype=float)
    mass: wp.array(dtype=float)
    owner: wp.array(dtype=int)
    offsets: wp.array(dtype=int)
    other: wp.array(dtype=int)
    bond: wp.array(dtype=wp.vec3)
    crease: wp.array2d(dtype=wp.vec3i)
    freq: wp.array(dtype=float)
    near: wp.array2d(dtype=int)
    count: wp.array(dtype=int)
    failure: wp.array(dtype=int)
    diagnostics: wp.array2d(dtype=float)
    fault: wp.array2d(dtype=wp.vec3)


@wp.kernel
def neighbors(s: Network, grid: wp.uint64, margin: float):
    i = wp.tid()
    x = s.x[i]
    n = int(0)  # noqa: UP018, RUF046 - mutable Warp local
    for j in wp.hash_grid_query(grid, x, s.r[i] + 0.00075 + margin):
        if wp.length(x - s.x[j]) < s.r[i] + s.r[j] + margin and (
            s.owner[i] != s.owner[j] or wp.length(s.rest[i] - s.rest[j]) > 2.65 * s.r[i]
        ):
            if n < s.near.shape[1]:
                s.near[i, n] = j
                n += 1
            else:
                s.failure[0] = 1
    s.count[i] = n


@wp.func
def stress(s: Network, i: int, x: wp.vec3, v: wp.vec3):
    f = wp.vec3()
    for a in range(s.offsets[i], s.offsets[i + 1]):
        j = s.other[a]
        b = s.bond[a]
        d = s.x[j] - x
        dv = s.v[j] - v
        # No fracture in this task. Restore compression in addition to
        # the tensile response of the shared axial fiber.
        length = wp.length(d)
        if length > b[0]:
            t, _damage = tensile_bond(d, dv, b[0], b[1], b[2], 1.0, 0.0)
            f += t
        else:
            axis = d / wp.max(length, 1.0e-10)
            f += axis * (b[1] * (length - b[0]) + b[2] * wp.dot(dv, axis))
    # Discrete bending energy of the thin cut sheets. Each triplet
    # contributes equal and opposite forces to its middle and both ends.
    w = s.freq[i]
    if w > 0.0:
        bnd = wp.vec3()
        for k in range(6):
            ids = s.crease[i, k]
            if ids[0] >= 0:
                l = ids[0]
                a = ids[1]
                r = ids[2]
                d2 = (s.x[l] - s.x[a]) + (s.x[r] - s.x[a])
                dv2 = s.v[l] + s.v[r] - 2.0 * s.v[a]
                bnd += wp.where(i == a, 2.0, -1.0) * (w * d2 + 0.095 * dv2)
        f += s.mass[i] * w * bnd
    return f


@wp.func
def repulsion(n: wp.vec3, depth: float, v: wp.vec3, w: float, zeta: float, mu: float):
    vn = wp.dot(n, v)
    # Unilateral support. Normal damping only while closing.
    load = w * wp.max(0.0, w * depth - 2.0 * zeta * wp.min(vn, 0.0))
    vt = v - vn * n
    return load * n - wp.min(w * 0.65, mu * load / wp.max(wp.length(vt), 1.0e-7)) * vt


@wp.func
def others(s: Network, i: int, x: wp.vec3, v: wp.vec3):
    f = wp.vec3()
    for a in range(s.count[i]):
        j = s.near[i, a]
        d = x - s.x[j]
        l = wp.length(d)
        gap = s.r[i] + s.r[j] - l
        if gap > 0.0:
            mass = s.mass[i] * s.mass[j] / (s.mass[i] + s.mass[j])
            f += mass * repulsion(
                d / wp.max(l, 1.0e-9), gap, v - s.v[j], 11800.0, 0.46, 0.45
            )
            s.diagnostics[i, 0] = wp.max(s.diagnostics[i, 0], gap)
    return f


@wp.func
def ladle(x: wp.vec3, up: wp.vec3, r: float):
    # Distance to the closest point on a hollow stainless hemisphere.
    y = x - wp.max(wp.dot(x, up), 0.0) * up
    return x - (r + 0.00055) * y / wp.max(wp.length(y), 1.0e-10)


@wp.func
def surface(p: sw.Pool, j: int):
    return p.bed[0, j] + float(p.h[0, j])


@wp.struct
class Pan:
    p: sw.Pool
    gel: wp.array(dtype=float)
    impulse: wp.array(dtype=wp.vec3)
    wet: float


@wp.func
def griddle(a: Pan, s: Network, i: int, x: wp.vec3, v: wp.vec3, dt: float):
    p = a.p
    u = x[0] / p.dx + 0.5 * float(p.cols - 1)
    b = x[1] / p.dx + 0.5 * float(p.rows - 1)
    j = int(u) + int(b) * p.cols
    du = u - float(int(u))
    db = b - float(int(b))
    z00 = surface(p, j)
    z10 = surface(p, j + 1)
    z01 = surface(p, j + p.cols)
    z11 = surface(p, j + p.cols + 1)
    bottom = wp.lerp(z00, z10, du)
    top = wp.lerp(z01, z11, du)
    z = wp.lerp(bottom, top, db)
    n = wp.normalize(wp.vec3(wp.lerp(z00 - z10, z01 - z11, db), bottom - top, p.dx))
    depth = (z - x[2]) * n[2] + s.skin[i]
    f = wp.vec3()
    if depth > 0.0:
        # A wet layer allows a larger indentation and dissipates sliding.
        # Outside actual contact there is no force or attachment.
        w = wp.vec4((1.0 - du) * (1.0 - db), du * (1.0 - db), (1.0 - du) * db, du * db)
        indices = wp.vec4i(j, j + 1, j + p.cols, j + p.cols + 1)
        h = float(0.0)  # noqa: UP018 - mutable Warp local
        g = float(0.0)  # noqa: UP018 - mutable Warp local
        vel = wp.vec2()
        for k in range(4):
            idx = indices[k]
            vol = w[k] * float(p.h[0, idx])
            h += vol
            g += vol * a.gel[idx]
            vel += vol * p.speed[0, idx]
        coverage = a.wet * wp.clamp(h / 0.0006, 0.0, 1.0)
        mobile = coverage * wp.clamp(1.0 - g / wp.max(h, 1.0e-9), 0.0, 1.0)
        vel *= mobile / wp.max(h, 1.0e-9)
        rel = v - wp.vec3(vel[0], vel[1], 0.0)
        freq = 13200.0 - 10700.0 * coverage - 1340.0 * mobile
        vn = wp.dot(rel, n)
        # Compressible support and squeeze damping on unloading as well
        # as loading. Only the egg can generate viscous pull on withdrawal.
        approach = wp.where(coverage > 0.0, 0.0, wp.min(vn, 0.0))
        normal = freq * wp.max(0.0, freq * depth - 0.6 * approach)
        # The denser crepe supports deep indentations through the coating.
        normal += coverage * 9300.0**2.0 * wp.max(0.0, depth - 0.00014 - 0.7 * h)
        shear = rel - vn * n
        load = (
            normal * n
            - wp.min(0.6 * freq, 0.53 * normal / wp.max(wp.length(shear), 1.0e-7))
            * shear
        )
        # Viscous shear from the wetted underside, capped by the
        # change that can be dissipated over a local response time.
        wetting = wp.clamp(depth / 0.000044, 0.0, 1.0)
        drag = wetting * (5200.0 * coverage + 2300.0 * mobile)
        squeeze = wetting * (10200.0 * coverage + 2400.0 * mobile)
        f = s.mass[i] * (load - drag * shear - squeeze * vn * n)
        if coverage > 0.0:
            impulse = dt * wp.vec3(-f[0], -f[1], f[2])
            for k in range(4):
                wp.atomic_add(a.impulse, indices[k], w[k] * impulse)
        s.diagnostics[i, 1] = wp.max(s.diagnostics[i, 1], depth)
        s.diagnostics[i, 2] += wp.length(f) * dt
    return f


@wp.kernel
def pushed(a: Pan):
    # Impulses integrated over a film step drive the wet faces before
    # implicit bottom drag and the shared conservative transport update.
    i = wp.tid()
    p = a.p
    if i % p.cols >= p.cols - 1 or i >= p.cols * (p.rows - 1):
        return
    q = a.impulse[i]
    v = p.speed[0, i]
    for k in range(2):
        j = i + wp.where(k == 0, 1, p.cols)
        z = a.impulse[j]
        h = 0.5 * float(p.h[0, i] + p.h[0, j])
        if h > 1.0e-5:
            v[k] += ((q[2] - z[2]) / p.dx + 0.5 * (q[k] + z[k]) / h) / (
                RHO * p.dx * p.dx
            )
    p.speed[0, i] = v


@wp.kernel
def external(
    s: Network,
    a: Pan,
    tool: wp.array(dtype=wp.vec3),
    out: wp.array(dtype=wp.vec3),
    r: float,
    t: float,
    dt: float,
):
    i = wp.tid()
    x = s.x[i]
    v = s.v[i]
    m = s.mass[i]
    f = m * wp.vec3(0.0, 0.0, -9.81) + stress(s, i, x, v) + others(s, i, x, v)
    body = int(-1)  # noqa: UP018, RUF046 - mutable Warp local
    load = wp.vec3()
    arm = wp.vec3()
    offset = x - (tool[0] + t * tool[2])
    if wp.length(offset) < r + 0.004:
        up = wp.normalize(tool[1] + t * wp.cross(tool[3], tool[1]))
        d = ladle(offset, up, r)
        depth = s.r[i] + 0.00055 - wp.length(d)
        if depth > 0.0:
            rel = v - (tool[2] + wp.cross(tool[3], offset))
            load = m * repulsion(wp.normalize(d), depth, rel, 12600.0, 0.47, 0.17)
            s.diagnostics[i, 3] = wp.max(s.diagnostics[i, 3], depth)
            body = 0
            arm = x - tool[4]
    q = x - tool[5]
    if -0.0009 < q[2] < 0.014 and wp.length(wp.vec2(q[0], q[1])) < 0.166:
        rel = v - (tool[6] + wp.cross(tool[7], q))
        load = griddle(a, s, i, q, rel, dt)
        body = 2
        arm = x - tool[8]
    elif x[2] < s.skin[i]:
        f += m * repulsion(
            wp.vec3(0.0, 0.0, 1.0), s.skin[i] - x[2], v, 12300.0, 0.6, 0.44
        )
    if body >= 0 and wp.length(load) > 0.0:
        wp.atomic_add(out, body, -load)
        wp.atomic_add(out, body + 1, wp.cross(arm, -load))
    s.force[i] = f + load


@wp.kernel
def integrate(s: Network, dt: float):
    i = wp.tid()
    v = s.v[i] + s.force[i] * (dt / s.mass[i])
    if not wp.isfinite(v) or wp.length(v) > 4.0:
        first = wp.atomic_add(s.failure, 1, 1)
        if first == 0:
            s.fault[0, 0] = s.x[i]
            s.fault[0, 1] = v
            s.fault[0, 2] = s.v[i]
            s.fault[0, 3] = wp.vec3(float(i), float(s.owner[i]), s.diagnostics[i, 1])
    x = s.x[i]
    d = dt * v + s.error[i]
    y = x + d
    s.error[i] = d - (y - x)
    s.x[i] = y
    s.v[i] = v


class Portion:
    def __init__(self, cut, flow, hz, r, wet=True):
        dev = flow.dev
        self.flow = flow
        self.r = r
        self.n = len(cut.x)
        self.hz = hz
        self.steps = int(np.ceil(39000 / hz))
        self.dt = 1 / (hz * self.steps)
        with wp.ScopedDevice(dev):
            s = self.s = Network()
            for key, arr in [("x", cut.x), ("rest", cut.rest), ("bond", cut.bonds)]:
                setattr(s, key, wp.array(arr, dtype=wp.vec3))
            for key in ("error", "v", "force"):
                setattr(s, key, wp.zeros_like(s.x))
            for key in ("offsets", "other", "owner"):
                setattr(s, key, wp.array(getattr(cut, key), dtype=int))
            for key, arr in [("r", cut.rad), ("skin", cut.skin), ("mass", cut.mass)]:
                setattr(s, key, wp.array(arr, dtype=float))
            triplets = np.full((self.n, 6, 3), -1, dtype=np.int32)
            for j, k in enumerate(cut.kind):
                if k in (0, 4):
                    continue
                ids = np.arange(cut.start[j], cut.start[j + 1]).reshape(SHAPES[k])
                for axis, rows in enumerate([ids, ids.T]):
                    for a in range(rows.shape[1] - 2):
                        tri = rows[:, a : a + 3]
                        for z in range(3):
                            triplets[tri[:, z], axis * 3 + z] = tri
            s.crease = wp.array(triplets, dtype=wp.vec3i)
            s.freq = wp.array(
                np.array([0, 4350, 1610, 770, 0])[cut.kind[cut.owner]], dtype=float
            )
            s.near = wp.empty((self.n, 72), dtype=int)
            s.count = wp.empty(self.n, dtype=int)
            s.failure = wp.zeros(2, dtype=int)
            s.fault = wp.zeros((1, 4), dtype=wp.vec3)
            s.diagnostics = wp.zeros((self.n, 4), dtype=float)
            self.tri = wp.array(cut.tri, dtype=int)
            self.area = wp.empty_like(s.x)
            self.motion = wp.zeros(9, dtype=wp.vec3)
            self.wrench = wp.zeros(4, dtype=wp.vec3)
            self.grid = wp.HashGrid(32, 32, 16, device=dev)
            self.grid.reserve(self.n)
            a = self.pan = Pan()
            a.p = flow.pool
            a.gel = flow.setting
            a.impulse = wp.zeros(flow.n**2, dtype=wp.vec3)
            a.wet = float(wet)
            for kernel in (external, add_air_drag):
                wp.load_module(kernel.module, device=dev)
            with wp.ScopedCapture(device=dev, force_module_load=False) as cap:
                self.advance()
            self.graph = cap.graph
            with wp.ScopedCapture(device=dev, force_module_load=False) as cap:
                wp.launch(pushed, flow.n**2, inputs=[a])
                a.impulse.zero_()
                flow.advance(False)
            self.update = cap.graph

    def advance(self):
        s = self.s
        self.wrench.zero_()
        # The compact neighbor list persists for one rigid-body step.
        pad = 3.35 / self.hz
        self.grid.build(s.x, 0.0015 + pad)
        wp.launch(neighbors, self.n, inputs=[s, self.grid.id, pad])
        self.area.zero_()
        wp.launch(vertex_vector_area, len(self.tri), inputs=[s.x, self.tri, self.area])
        for step in range(self.steps):
            wp.launch(
                external,
                self.n,
                inputs=[
                    s,
                    self.pan,
                    self.motion,
                    self.wrench,
                    self.r,
                    step * self.dt,
                    self.dt,
                ],
            )
            wp.launch(
                add_air_drag, self.n, inputs=[s.v, self.area, 0.72, 0.07, s.force]
            )
            wp.launch(integrate, self.n, inputs=[s, self.dt])

    def step(self, motion, film):
        self.motion.assign(motion)
        wp.capture_launch(self.graph)
        if film:
            wp.capture_launch(self.update)
        return self.wrench.numpy().copy() / self.steps

    def check(self):
        error = self.s.failure.numpy()
        if error.any():
            print(
                self.s.fault.numpy(), self.s.diagnostics.numpy().max(axis=0), flush=True
            )
            raise RuntimeError(
                f"Neighbor overflow or unstable food velocity: {error.tolist()}"
            )
        self.flow.check()
