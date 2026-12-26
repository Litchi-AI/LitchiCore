"""Finger/tool contact diagnostics and reciprocal coupling to deformable dough."""

import numpy as np
import warp as wp

from litchisim.engine.robot.sharpa_control import effort
from litchisim.engine.robot.sharpa_wave import DIGITS, SIDES, N

from .physics import DX, SKIN, Solid, Tools, segment, traction


@wp.kernel
def aim(
    i: wp.array(dtype=int),
    gain: wp.array2d(dtype=wp.vec2),
    delta: wp.array(dtype=wp.vec2),
    enabled: wp.array(dtype=int),
    blocked: wp.array(dtype=int),
    stop: wp.array(dtype=int),
    action: wp.array2d(dtype=float),
):
    e, j = wp.tid()
    if enabled[e] == 0 and blocked[e] == 0 and stop[e] == 0:
        action[e, j + 29] += wp.dot(gain[i[0], j], delta[e])
        action[e, j + 87] += wp.dot(gain[i[0], j + 7], delta[e])


@wp.kernel
def monitor(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    u: wp.array2d(dtype=float),
    limits: wp.array(dtype=wp.vec2),
    speed: wp.array(dtype=float),
    caps: wp.array(dtype=float),
    peak: wp.array2d(dtype=float),
    worst: wp.array2d(dtype=float),
    n: wp.array(dtype=int),
    budget: int,
):
    e, j = wp.tid()
    rate = wp.abs(v[e, j]) / speed[j]
    power = wp.abs(u[e, j]) / caps[j]
    diff = wp.max(q[e, j] - limits[j][1], limits[j][0] - q[e, j])
    if j % 29 < 7:
        wp.atomic_max(peak, e, 0, rate)
        wp.atomic_max(peak, e, 1, power)
        wp.atomic_max(peak, e, 2, diff)
    else:
        wp.atomic_max(worst, e, 0, rate)
        wp.atomic_max(worst, e, 1, power)
        wp.atomic_max(worst, e, 2, diff)
    if j == 0:
        wp.atomic_max(peak, e, 3, float(n[0]))
        wp.atomic_max(peak, e, 4, float(n[0]) / float(budget))


@wp.kernel
def tools(
    n: wp.array(dtype=int),
    world: wp.array(dtype=int),
    pair: wp.array(dtype=wp.vec2i),
    dist: wp.array(dtype=float),
    force: wp.array(dtype=wp.spatial_vector),
    roles: wp.array(dtype=int),
    grip: wp.array2d(dtype=float),
    worst: wp.array2d(dtype=float),
):
    i = wp.tid()
    if i >= n[0]:
        return
    e = world[i]
    x, y = roles[pair[i][0]], roles[pair[i][1]]
    lo, hi = wp.min(x, y), wp.max(x, y)
    f = wp.abs(force[i][0])
    if lo >= 0 and lo < 10 and hi == 12 + lo // 5:
        wp.atomic_add(grip, e, lo, f)
        wp.atomic_max(worst, e, 3, -dist[i])
        wp.atomic_max(worst, e, 4, f)
    elif lo == -2 and hi == 14:
        wp.atomic_max(worst, e, 5, -dist[i])
    else:
        wp.atomic_max(worst, e, 6, -dist[i])
        wp.atomic_max(worst, e, 7, f)


@wp.struct
class Fingers:
    body: wp.array(dtype=int)
    axial: wp.array(dtype=int)
    count: wp.array(dtype=int)
    near: wp.array2d(dtype=int)
    end: wp.array(dtype=wp.vec3)
    r: wp.array(dtype=float)
    x: wp.array2d(dtype=wp.vec3)
    rot: wp.array2d(dtype=wp.mat33)
    here: wp.array2d(dtype=wp.vec3)
    root: wp.array2d(dtype=wp.vec3)
    last: wp.array2d(dtype=wp.vec3)
    base: wp.array2d(dtype=wp.vec3)
    loads: wp.array2d(dtype=float)
    dt: float


@wp.kernel
def locate(h: Fingers):
    e, k = wp.tid()
    b = h.body[k]
    h.root[e, k] = h.x[e, b]
    h.here[e, k] = h.x[e, b] + h.rot[e, b] * h.end[k]


@wp.kernel
def candidates(s: Solid, h: Fingers, alpha: float):
    # The convex hull of all deformed nodes bounds every axial contact
    # sample. Rebuild this conservative height test every material substep.
    e, k = wp.tid()
    a = wp.lerp(h.base[e, k], h.root[e, k], alpha)
    b = wp.lerp(h.last[e, k], h.here[e, k], alpha)
    top = float(0.0)
    for j in range(32):
        top = wp.max(top, s.ceiling[e, j])
    if wp.min(a[2], b[2]) <= top + h.r[k] + SKIN + 1.0e-6:
        slot = wp.atomic_add(h.count, e, 1)
        h.near[e, slot] = k


@wp.func
def sample(
    s: Solid, t: Tools, h: Fingers, alpha: float, e: int, k: int, j: int, bonds: int
):
    a = wp.lerp(h.base[e, k], h.root[e, k], alpha)
    b = wp.lerp(h.last[e, k], h.here[e, k], alpha)
    r = h.r[k]
    i = j
    end = j
    count = 1
    if bonds != 0:
        if s.field[e, j] <= 0.0:
            return
        i, end = s.links[j][0], s.links[j][1]
        count = 3
    x, y = s.x[e, i], s.x[e, end]
    middle = 0.5 * (x + y)
    if wp.abs(middle[2] - 0.5 * (a[2] + b[2])) > r + SKIN + 0.5 * (
        wp.abs(a[2] - b[2]) + wp.abs(x[2] - y[2])
    ):
        return
    if wp.length(segment(middle, a, b - a)) > SKIN + r + 0.5 * wp.length(x - y):
        return
    for n in range(count):
        u = float(n + 1) * 0.25
        p = wp.lerp(x, y, u)
        z = wp.clamp(wp.dot(p - a, b - a) / wp.dot(b - a, b - a), 0.0, 1.0)
        delta = p - wp.lerp(a, b, z)
        depth = SKIN + r - wp.length(delta)
        if depth <= 0.0:
            continue
        vel = (
            wp.lerp(h.root[e, k] - h.base[e, k], h.here[e, k] - h.last[e, k], z) / h.dt
        )
        rel = wp.lerp(s.v[e, i], s.v[e, end], u) - vel
        f = traction(depth, wp.normalize(delta), rel, 365.0, 0.78)
        if bonds != 0:
            f = 0.39 * traction(depth, wp.normalize(delta), rel, 470.0, 0.78)
            wp.atomic_add(s.force, e, i, f * (1.0 - u))
            wp.atomic_add(s.force, e, end, f * u)
        else:
            wp.atomic_add(s.force, e, i, f)
        body = h.body[k]
        oppose = -t.weight * f
        wp.atomic_add(
            t.wrench,
            e,
            body,
            wp.spatial_vector(oppose, wp.cross(p - t.com[e, body], oppose)),
        )
        wp.atomic_add(h.loads, e, k, wp.length(oppose))
        if k < 2:
            wp.atomic_add(t.loads, e, k + 2, wp.length(oppose))


@wp.kernel
def touch(s: Solid, t: Tools, h: Fingers, alpha: float):
    e, i = wp.tid()
    count = h.count[e]
    if count == 0:
        return
    nodes = s.x.shape[1]
    if i < nodes:
        for slot in range(count):
            sample(s, t, h, alpha, e, h.near[e, slot], i, 0)
    else:
        j = h.axial[i - nodes]
        for slot in range(count):
            k = h.near[e, slot]
            if k < 2:
                sample(s, t, h, alpha, e, k, j, 1)


class Grasp:
    def __init__(self, s):
        m, d, n = s.m, s.arm.data, s.worlds
        self.caps = wp.array(m.actuator_ctrlrange[:, 1].copy(), dtype=float)
        names = [m.geom(i).name for i in range(m.ngeom)]
        parts = [side + "_" + digit + "_" for side in SIDES for digit in DIGITS]
        handles = ("pin_handle", "pin_right" if s.roll_only else "blade_handle")
        roles = []
        for name in names:
            role = next(
                (k for k, prefix in enumerate(parts) if name.startswith(prefix)), -1
            )
            if name in handles:
                role = 12 + handles.index(name)
            if name in ("board", "counter"):
                role = -2
            if (
                name in ("pin_roller", "blade_steel")
                or "_foot" in name
                or (s.roll_only and name == "blade_handle")
            ):
                role = 14
            roles.append(role)
        self.roles = wp.array(roles, dtype=int)
        self.ids = wp.array(np.arange(d.naconmax), dtype=int)
        self.force = wp.zeros(d.naconmax, dtype=wp.spatial_vector)
        self.loads = wp.zeros((n, 10), dtype=float)
        self.worst = wp.zeros((n, 8), dtype=float)
        self.h = h = Fingers()
        delta = s.g.pos[s.g.bonds[:, 1]] - s.g.pos[s.g.bonds[:, 0]]
        axial = np.flatnonzero(np.linalg.norm(delta, axis=1) <= DX * 1.01)
        h.axial = wp.array(axial, dtype=int)
        h.count = wp.zeros(n, dtype=int)
        # Use a continuous distal capsule for dough tractions, ending at
        # the centre of the round pad used for rigid contacts.
        ordered = parts[5:] + parts[:5]
        bones = [m.geom(prefix + "DP_pad").id for prefix in ordered]
        bones.extend(
            m.geom(prefix + ("MC_skin" if "thumb" in prefix else "MP_skin")).id
            for prefix in ordered
        )
        bones.extend(m.geom(prefix + "PP_skin").id for prefix in ordered)
        h.body = wp.array(m.geom_bodyid[bones], dtype=int)
        h.r = wp.array(m.geom_size[bones, 0], dtype=float)
        ends = 2.0 * m.geom_pos[bones]
        ends[:10] *= 0.5
        h.end = wp.array(ends, dtype=wp.vec3)
        h.x, h.rot = d.xpos, d.xmat
        h.dt = s.dt
        self.shape = (n, len(bones))
        h.near = wp.empty(self.shape, dtype=int)
        h.here = wp.empty(self.shape, dtype=wp.vec3)
        h.root = wp.empty_like(h.here)
        h.loads = wp.zeros(self.shape, dtype=float)
        p = s.host.xpos[m.geom_bodyid[bones]]
        q = 2.0 * s.host.geom_xpos[bones] - p
        q[:10] = s.host.geom_xpos[bones[:10]]
        self.start = wp.array(np.tile(p, (n, 1, 1)), dtype=wp.vec3)
        self.tip = wp.array(np.tile(q, (n, 1, 1)), dtype=wp.vec3)
        h.last = wp.clone(self.tip)
        h.base = wp.clone(self.start)
        self.reset()

    def reset(self):
        self.loads.zero_()
        self.worst.zero_()
        self.h.loads.zero_()
        wp.copy(self.h.here, self.tip)
        wp.copy(self.h.root, self.start)
        self.end()

    def control(self, s):
        d = s.arm.data
        wp.launch(
            aim,
            (s.worlds, 7),
            inputs=[s.i, s.jac, s.shift, s.enabled, s.blocked, s.stop, s.action],
        )
        wp.launch(
            effort,
            (s.worlds, N),
            inputs=[d.qpos, d.qvel, d.qfrc_bias, s.action, self.caps, d.ctrl],
        )

    def measure(self, s):
        d = s.arm.data
        self.loads.zero_()
        s.arm.contact_forces(self.ids, False, self.force)
        wp.launch(
            tools,
            d.naconmax,
            inputs=[
                d.nacon,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                self.force,
                self.roles,
                self.loads,
                self.worst,
            ],
        )
        wp.launch(
            monitor,
            (s.worlds, N),
            inputs=[
                d.qpos,
                d.qvel,
                d.ctrl,
                s.limits,
                s.speed_limit,
                self.caps,
                s.peak,
                self.worst,
                d.nacon,
                d.naconmax,
            ],
        )

    def begin(self, dt):
        self.h.loads.zero_()
        wp.launch(locate, self.shape, inputs=[self.h])

    def apply(self, g, alpha):
        self.h.count.zero_()
        wp.launch(candidates, self.shape, inputs=[g.s, self.h, alpha])
        work = g.num, g.shape[1] + len(self.h.axial)
        wp.launch(touch, work, inputs=[g.s, g.t, self.h, alpha])

    def end(self):
        wp.copy(self.h.last, self.h.here)
        wp.copy(self.h.base, self.h.root)
