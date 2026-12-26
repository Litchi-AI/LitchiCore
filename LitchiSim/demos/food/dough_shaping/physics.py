"""A finite-strain dough lattice with plastic flow, contact and swept cutting."""

import itertools

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.voxel_components import (
    component_labels,
    union_edge,
)
from litchisim.engine.backend.custom.voxel_cut import VoxelSweeps

from .arms import AXES, PAD, TIP, TOES

DX = 0.006
SKIN = 0.00265
MASS = 1120.0 * DX**3
# Self contact acts inside 3.5 mm. A bin slightly wider than twice this
# distance bounds each search to two bins per axis, including roundoff.
REPEL = 0.0035
BIN_SIZE = 2.0 * REPEL + 1.0e-6
HASH = 32 * 32 * 4
ZONE = 0.0017
EDGE = 0.00040
Cube = wp.types.vector(length=8, dtype=wp.int32)
Sides = wp.types.vector(length=12, dtype=wp.int32)


def lattice(roll_only=False):
    """Link every axial and face-diagonal pair. No blade coordinates enter here."""
    dims = (25, 27, 3) if roll_only else (19, 25, 3)
    keys = np.array(list(np.ndindex(*dims)))
    if roll_only:
        theta = -0.48
        fxy = (keys[:, :2] - [12.0, 13.0]) @ np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        uv = fxy / np.array([10.51, 11.83])
        rad = 1.0 + 0.027 * np.cos(3.0 * np.arctan2(uv[:, 1], uv[:, 0]) + 0.52)
        keys = keys[(np.abs(uv) ** 2.34).sum(1) <= rad]
    else:
        uv = keys[:, :2] / ((np.array(dims[:2]) - 1) * 0.5) - 1.0
        keys = keys[(np.abs(uv) ** 2.6).sum(1) <= 1.01]
    ids = {tuple(key): i for i, key in enumerate(keys)}
    pos = DX * (keys - [(dims[0] - 1) * 0.5, (dims[1] - 1) * 0.5, 0.0])
    pos[:, 2] += SKIN
    if roll_only:
        pos[:, 1] += 0.005
    bonds = []
    cells = []
    directions = [
        v for v in itertools.product((-1, 0, 1), repeat=3) if 0 < sum(np.abs(v)) <= 2
    ]
    corners = np.array(list(np.ndindex(2, 2, 2)))
    for i, key in enumerate(keys):
        for v in directions:
            j = ids.get(tuple(key + v), -1)
            if j > i:
                bonds.append((i, j))
        block = [ids.get(tuple(key + c), -1) for c in corners]
        if min(block) >= 0:
            cells.append(block)
    lookup = {pair: k for k, pair in enumerate(bonds)}
    edges = [(i, i ^ b) for i in range(8) for b in (1, 2, 4) if i < (i ^ b)]
    sides = [[lookup[c[i], c[j]] for i, j in edges] for c in cells]
    return (
        pos,
        np.asarray(bonds, np.int32),
        np.asarray(cells, np.int32),
        np.asarray(sides, np.int32),
    )


@wp.struct
class Solid:
    x: wp.array2d(dtype=wp.vec3)
    v: wp.array2d(dtype=wp.vec3)
    force: wp.array2d(dtype=wp.vec3)
    links: wp.array(dtype=wp.vec2i)
    cells: wp.array(dtype=Cube)
    sides: wp.array(dtype=Sides)
    length: wp.array(dtype=float)
    rest: wp.array2d(dtype=float)
    field: wp.array2d(dtype=float)
    samples: wp.array2d(dtype=wp.vec3)
    press: wp.array2d(dtype=wp.uint8)
    ceiling: wp.array2d(dtype=float)
    bucket: wp.array2d(dtype=int)
    nxt: wp.array2d(dtype=int)
    shear: float
    bulk: float
    flow: float
    yield_strain: float
    friction: float
    peak: wp.array2d(dtype=float)


@wp.struct
class Tools:
    radius: float
    span: float
    blade: float
    board_center: wp.vec2
    board_half: wp.vec2
    rolling_drag: float
    origin: wp.array2d(dtype=wp.vec3)
    rot: wp.array2d(dtype=wp.mat33)
    previous: wp.array2d(dtype=wp.transform)
    twist: wp.array2d(dtype=wp.spatial_vector)
    rod: wp.array(dtype=int)
    com: wp.array2d(dtype=wp.vec3)
    wrench: wp.array2d(dtype=wp.spatial_vector)
    crimper: int
    toes: wp.array(dtype=wp.vec3)
    axes: wp.array(dtype=wp.vec3)
    spinner: wp.array2d(dtype=float)
    loads: wp.array2d(dtype=float)
    cut: wp.array(dtype=int)
    toughness: float
    weight: float


@wp.func
def react(t: Tools, e: int, a: int, q: wp.vec3, f: wp.vec3):
    arm = t.rod[a]
    force = -t.weight * f
    torque = wp.cross(q - t.com[e, arm], force)
    wp.atomic_add(t.wrench, e, arm, wp.spatial_vector(force, torque))


@wp.kernel(enable_backward=False)
def motion(t: Tools, hz: float, edge: wp.array3d(dtype=wp.vec3)):
    e, a = wp.tid()
    p = t.origin[e, a]
    r = t.rot[e, a]
    prior = t.previous[e, a]
    old = wp.transform_get_translation(prior)
    rot = wp.transform_get_rotation(prior)
    now = wp.quat_from_matrix(r)
    if wp.dot(now, rot) < 0.0:
        now = -now
    dq = now * wp.quat_inverse(rot)
    t.twist[e, a] = wp.spatial_vector(
        (p - old) * hz, wp.vec3(dq[0], dq[1], dq[2]) * (2.0 * hz)
    )
    if a == 1:
        for j in range(2):
            off = wp.vec3(t.blade * float(2 * j - 1), 0.0, 0.0)
            edge[e, 0, j] = wp.transform_point(prior, off)
            edge[e, 1, j] = p + r * off


@wp.func
def velocity(t: Tools, e: int, a: int, p: wp.vec3):
    w = t.twist[e, a]
    return wp.spatial_top(w) + wp.cross(wp.spatial_bottom(w), p - t.origin[e, a])


@wp.kernel(enable_backward=False)
def crossings(s: Solid, t: Tools):
    # One persistent material sample per link. Its probe is the intersection
    # with the current blade plane. Only the finite swept edge can cut it.
    e, k = wp.tid()
    s.samples[e, k] = wp.vec3(0.0, 0.0, 5.0)
    s.press[e, k] = wp.uint8(0)
    if s.field[e, k] <= 0.0 or t.cut[e] == 0:
        return
    ids = s.links[k]
    i, j = ids[0], ids[1]
    x, y = s.x[e, i], s.x[e, j]
    p = t.origin[e, 1]
    m = wp.transpose(t.rot[e, 1])
    u = m * (x - p)
    v = m * (y - p)
    if (u[1] < 0.0) == (v[1] < 0.0):
        return
    alpha = u[1] / (u[1] - v[1])
    point = x + (y - x) * alpha
    local = u + (v - u) * alpha
    rel = velocity(t, e, 1, point) - wp.lerp(s.v[e, i], s.v[e, j], alpha)
    approach = -(m * rel)[2]
    if approach <= 0.0:
        return
    s.samples[e, k] = point
    # Line traction integrated over a finite fracture process zone. Five
    # links per axial section share the work Gc * dx^2. It opposes advance
    # before rupture and acts equally on material and wrist.
    if wp.abs(local[0]) < t.blade and local[2] < -EDGE and local[2] > -(ZONE + EDGE):
        s.press[e, k] = wp.uint8(1)


@wp.kernel(enable_backward=False)
def stress(s: Solid, t: Tools, dt: float):
    e, k = wp.tid()
    if s.field[e, k] <= 0.0:
        return
    ids = s.links[k]
    i, j = ids[0], ids[1]
    x, y = s.x[e, i], s.x[e, j]
    d = y - x
    length = wp.max(wp.length(d), 1.0e-8)
    axis = d / length
    speed = wp.dot(s.v[e, j] - s.v[e, i], axis)
    rest = s.rest[e, k]
    extension = length - rest
    excess = extension - wp.clamp(
        extension, -s.yield_strain * rest, s.yield_strain * rest
    )
    base = s.length[k]
    s.rest[e, k] = wp.clamp(rest + excess * (s.flow * dt), 0.33 * base, 2.1 * base)
    f = axis * (s.shear * extension + 0.046 * speed)
    cut = wp.vec3()
    if s.press[e, k] != wp.uint8(0):
        mag = t.toughness * (DX * DX / (5.0 * ZONE))
        cut = t.rot[e, 1] * wp.vec3(0.0, 0.0, -mag)
        # Limit the reaction to closing motion, including within substeps.
        closing = wp.dot(
            velocity(t, e, 1, (x + y) * 0.5) - (s.v[e, i] + s.v[e, j]) * 0.5,
            wp.normalize(cut),
        )
        cut *= wp.clamp(closing / 0.005, 0.0, 1.0)
        react(t, e, 1, (x + y) * 0.5, cut)
        wp.atomic_add(t.loads, e, 1, t.weight * wp.length(cut))
    wp.atomic_add(s.force, e, i, f + cut * 0.5)
    wp.atomic_add(s.force, e, j, -f + cut * 0.5)


@wp.func
def basis(k: int):
    return wp.vec3(
        float(2 * ((k // 4) % 2) - 1),
        float(2 * ((k // 2) % 2) - 1),
        float(2 * (k % 2) - 1),
    )


@wp.kernel(enable_backward=False)
def volume(s: Solid):
    # Reduced-integration hexahedron. Opposite face centroids give the
    # deformation gradient. Differentiate K*V0*(det(F)-1)^2/2 for nodal loads.
    e, i = wp.tid()
    sides = s.sides[i]
    for j in range(12):
        if s.field[e, sides[j]] <= 0.0:
            return
    ids = s.cells[i]
    F = wp.mat33()
    rate = wp.mat33()
    for j in range(8):
        b = basis(j) * (0.25 / DX)
        F += wp.outer(s.x[e, ids[j]], b)
        rate += wp.outer(s.v[e, ids[j]], b)
    a, b1, c = (
        F * wp.vec3(1.0, 0.0, 0.0),
        F * wp.vec3(0.0, 1.0, 0.0),
        F * wp.vec3(0.0, 0.0, 1.0),
    )
    cof = wp.matrix_from_cols(wp.cross(b1, c), wp.cross(c, a), wp.cross(a, b1))
    ratio = wp.determinant(F)
    wp.atomic_max(s.peak, e, 0, 1.0 - ratio)
    wp.atomic_max(s.peak, e, 1, ratio - 1.0)
    p = s.bulk * (1.0 - ratio - 0.00038 * wp.ddot(cof, rate))
    for j in range(8):
        wp.atomic_add(s.force, e, ids[j], (cof * basis(j)) * (0.25 * DX * DX * p))


@wp.func
def bucket(x: wp.vec3i):
    return ((x[0] & 31) * 32 + (x[1] & 31)) * 4 + (x[2] & 3)


@wp.func
def cell(p: wp.vec3):
    return wp.vec3i(
        int(wp.floor(p[0] / BIN_SIZE)),
        int(wp.floor(p[1] / BIN_SIZE)),
        int(wp.floor(p[2] / BIN_SIZE)),
    )


@wp.kernel(enable_backward=False)
def scatter(s: Solid):
    e, i = wp.tid()
    x = s.x[e, i]
    key = bucket(cell(x))
    # Stripe the height reduction so all nodes do not contend on one word.
    wp.atomic_max(s.ceiling, e, i % 32, x[2])
    s.nxt[e, i] = wp.atomic_exch(s.bucket, e, key, i)


@wp.func
def repel(s: Solid, e: int, i: int, p: wp.vec3, v: wp.vec3):
    f = wp.vec3()
    home = cell(p - wp.vec3(REPEL))
    for k in range(8):
        index = bucket(home + wp.vec3i(k // 4, (k // 2) % 2, k % 2))
        j = s.bucket[e, index]
        while j >= 0:
            d = p - s.x[e, j]
            if j != i and wp.dot(d, d) < REPEL * REPEL:
                r = wp.length(d)
                n = d / wp.max(1.0e-9, r)
                f += n * wp.max(
                    0.0, 130.0 * (REPEL - r) - 0.036 * wp.dot(n, v - s.v[e, j])
                )
            j = s.nxt[e, j]
    return f


@wp.func
def traction(d: float, n: wp.vec3, v: wp.vec3, k: float, mu: float):
    speed = wp.dot(v, n)
    tang = v - n * speed
    load = wp.max(0.0, d * k - 0.14 * speed)
    return n * load - tang * wp.min(0.26, mu * load / wp.max(wp.length(tang), 0.0001))


@wp.func
def segment(x: wp.vec3, p: wp.vec3, d: wp.vec3):
    return x - p - d * wp.clamp(wp.dot(x - p, d) / wp.dot(d, d), 0.0, 1.0)


@wp.kernel(enable_backward=False)
def support(s: Solid, t: Tools, alpha: float):
    # A rounded finger can slip between two stretched material nodes.
    # Sample the surviving axial links as well. Barycentric force scatter
    # keeps both the net force and its moment about the wrist unchanged.
    e, k = wp.tid()
    if s.field[e, k] <= 0.0 or s.length[k] > DX * 1.01:
        return
    pair = s.links[k]
    i, j = pair[0], pair[1]
    x = s.x[e, i]
    y = s.x[e, j]
    for a in range(2):
        p = wp.lerp(
            wp.transform_get_translation(t.previous[e, a]), t.origin[e, a], alpha
        )
        r = t.rot[e, a]
        axis = r * t.axes[a]
        start = p + r * t.toes[a]
        delta = segment((x + y) * 0.5, start, axis)
        if wp.length(delta) > TIP + SKIN + PAD + 0.5 * wp.length(x - y):
            continue
        for q in range(1, 4):
            u = float(q) * 0.25
            point = wp.lerp(x, y, u)
            d = segment(point, start, axis)
            lateral = r * wp.vec3(PAD, 0.0, 0.0)
            d -= lateral if wp.dot(d, lateral) > 0.0 else -lateral
            h = TIP + SKIN - wp.length(d)
            if h > 0.0:
                rel = wp.lerp(s.v[e, i], s.v[e, j], u) - velocity(t, e, a, point)
                f = 0.39 * traction(h, wp.normalize(d), rel, 470.0, 0.78)
                wp.atomic_add(s.force, e, i, f * (1.0 - u))
                wp.atomic_add(s.force, e, j, f * u)
                react(t, e, a, point, f)
                wp.atomic_add(t.loads, e, a + 2, t.weight * wp.length(f))


@wp.kernel(enable_backward=False)
def contact(s: Solid, t: Tools, alpha: float):
    e, i = wp.tid()
    x, v = s.x[e, i], s.v[e, i]
    f = repel(s, e, i, x, v) + wp.vec3(0.0, 0.0, -MASS * 9.81)
    if (
        x[2] < SKIN
        and wp.abs(x[0] - t.board_center[0]) < t.board_half[0]
        and wp.abs(x[1] - t.board_center[1]) < t.board_half[1]
    ):
        f += traction(SKIN - x[2], wp.vec3(0.0, 0.0, 1.0), v, 780.0, s.friction)
    for a in range(2):
        prev = t.previous[e, a]
        p = wp.lerp(wp.transform_get_translation(prev), t.origin[e, a], alpha)
        r = t.rot[e, a]
        q = wp.transpose(r) * (x - p)
        rel = wp.transpose(r) * (v - velocity(t, e, a, x))
        if t.crimper:
            toward = segment(q, t.toes[a], t.axes[a])
            toward -= wp.vec3(PAD if q[0] > 0.0 else -PAD, 0.0, 0.0)
            h = TIP + SKIN - wp.length(toward)
            if h > 0.0:
                f0 = r * traction(h, wp.normalize(toward), rel, 365.0, 0.78)
                react(t, e, a, x, f0)
                f += f0
                wp.atomic_add(t.loads, e, a + 2, t.weight * wp.length(f0))
        if a == 0:
            d = q - wp.vec3(wp.clamp(q[0], -t.span, t.span), 0.0, 0.0)
            h = t.radius + SKIN - wp.length(d)
            if h > 0.0:
                spin = wp.vec3(t.spinner[e, 1], 0.0, 0.0)
                radial = wp.normalize(d)
                point = d - radial * SKIN
                force = traction(h, radial, rel - wp.cross(spin, point), 390.0, 0.68)
                moment = -wp.cross(point, force)[0]
                wp.atomic_add(t.spinner, e, 2, moment)
                wp.atomic_add(t.loads, e, 0, t.weight * wp.length(force))
                # Bearing transmits transverse couples but allows axial rotation.
                react(t, e, a, x - r * radial * SKIN, r * force)
                wp.atomic_add(
                    t.wrench,
                    e,
                    t.rod[a],
                    wp.spatial_vector(
                        wp.vec3(), r * wp.vec3(-t.weight * moment, 0.0, 0.0)
                    ),
                )
                f += r * force
        elif wp.abs(q[0]) <= t.blade and q[2] < 0.062 and q[2] > 0.0:
            # A short double bevel opens the incision. Its side force is
            # independent of the fracture traction and persists when disabled.
            slope = 0.24 if q[2] < 0.0075 else 0.0
            h = SKIN + wp.min(0.0018, q[2] * 0.24) - wp.abs(q[1])
            if h > 0.0:
                side = 1.0 if q[1] >= 0.0 else -1.0
                n = wp.normalize(wp.vec3(0.0, side, -slope))
                force = r * traction(wp.min(h, q[2]), n, rel, 175.0, 0.13)
                react(t, e, a, x, force)
                f += force
    s.force[e, i] += f


@wp.kernel(enable_backward=False)
def integrate(s: Solid, t: Tools, dt: float):
    e, i = wp.tid()
    v = (s.v[e, i] + (dt / MASS) * s.force[e, i]) / (1.0 + dt * 3.0)
    x = s.x[e, i] + dt * v
    s.v[e, i] = v
    s.x[e, i] = x
    wp.atomic_max(s.peak, e, 2, wp.length(v))
    wp.atomic_max(s.peak, e, 3, -x[2])
    if i == 0:
        omega = t.spinner[e, 1]
        inertia = 0.5 * 0.174 * t.radius * t.radius
        omega = (omega + dt * t.spinner[e, 2] / inertia) / (1.0 + dt * t.rolling_drag)
        t.spinner[e, 1] = omega
        t.spinner[e, 0] += omega * dt
        t.spinner[e, 2] = 0.0


@wp.kernel(enable_backward=False)
def join(s: Solid, tree: wp.array2d(dtype=int)):
    e, k = wp.tid()
    if s.field[e, k] > 0.0:
        link = s.links[k]
        union_edge(tree, e, link[0], link[1])


@wp.kernel(enable_backward=False)
def update(t: Tools, peak: wp.array2d(dtype=float), stop: wp.array(dtype=int)):
    e, a = wp.tid()
    t.previous[e, a] = wp.transform(t.origin[e, a], wp.quat_from_matrix(t.rot[e, a]))
    mag = wp.length(wp.spatial_top(t.wrench[e, t.rod[a]]))
    peak[e, 4 + a] = wp.max(peak[e, 4 + a], mag)
    if mag > 40.0 or not wp.isfinite(mag):
        stop[e] = 1


class Dough:
    def __init__(
        self, station, *, shear, bulk, flow, yield_strain, friction, toughness
    ):
        self.num = n = station.worlds
        self.dt = station.dt
        self.steps = station.substeps
        self.pos, self.bonds, self.cells, sides = lattice(station.roll_only)
        self.shape = (n, len(self.pos))
        self.links = (n, len(self.bonds))
        self.tree = wp.empty(self.shape, dtype=int)
        self.labels = wp.empty_like(self.tree)
        self.edges = wp.empty((n, 2, 2), dtype=wp.vec3)
        self.cut = VoxelSweeps(
            wp.ones(len(self.bonds), dtype=float),
            (len(self.bonds), 1, 1),
            (0.0, 0.0, 0.0),
            DX,
            worlds=n,
        )
        self.s = s = Solid()
        s.x = wp.array(np.tile(self.pos, (n, 1, 1)), dtype=wp.vec3)
        self.start = wp.clone(s.x)
        s.v, s.force = wp.zeros_like(s.x), wp.zeros_like(s.x)
        s.links = wp.array(self.bonds, dtype=wp.vec2i)
        s.cells = wp.array(self.cells, dtype=Cube)
        s.sides = wp.array(sides, dtype=Sides)
        length = np.linalg.norm(np.diff(self.pos[self.bonds], axis=1)[:, 0], axis=1)
        s.length = wp.array(length, dtype=float)
        s.rest = wp.array(np.tile(length, (n, 1)), dtype=float)
        self.rest0 = wp.clone(s.rest)
        s.field = self.cut.combined
        s.samples = wp.empty(self.links, dtype=wp.vec3)
        s.press = wp.empty(self.links, dtype=wp.uint8)
        s.ceiling = wp.zeros((n, 32), dtype=float)
        s.bucket = wp.empty((n, HASH), dtype=int)
        s.nxt = wp.empty_like(self.tree)
        s.shear, s.bulk, s.flow, s.yield_strain, s.friction = (
            shear,
            bulk,
            flow,
            yield_strain,
            friction,
        )
        s.peak = wp.zeros((n, 6), dtype=float)
        self.fingers = None
        self.t = t = Tools()
        if station.roll_only:
            from . import rolling as geometry
        else:
            from . import arms as geometry
        t.radius, t.span, t.blade = geometry.RADIUS, geometry.SPAN, geometry.BLADE
        t.board_center = (
            wp.vec2(geometry.CX, geometry.CY)
            if station.roll_only
            else wp.vec2(0.0, 0.0)
        )
        t.board_half = wp.vec2(*geometry.BOARD[:2])
        t.rolling_drag = 54.0 if station.roll_only else 1.6
        t.crimper = int(not station.hands)
        d = station.arm.data
        t.origin, t.rot = d.site_xpos, d.site_xmat
        t.rod, t.com, t.wrench = station.rods, d.xipos, d.xfrc_applied
        t.twist = wp.zeros((n, 2), dtype=wp.spatial_vector)
        t.toes, t.axes = wp.array(TOES, dtype=wp.vec3), wp.array(AXES, dtype=wp.vec3)
        t.spinner = wp.zeros((n, 3), dtype=float)
        t.loads = wp.zeros((n, 4), dtype=float)
        t.cut = wp.ones(n, dtype=int)
        t.toughness, t.weight = toughness, 1.0 / self.steps
        t.previous = wp.array(np.tile(station.initial, (n, 1, 1)), dtype=wp.transform)
        self.pose0 = wp.clone(t.previous)
        self.components()

    def components(self):
        self.tree.fill_(-2)
        wp.launch(join, self.links, inputs=[self.s, self.tree])
        wp.launch(component_labels, self.shape, inputs=[self.tree, self.labels])

    def reset(self):
        if self.fingers is not None:
            self.fingers.reset()
        self.cut.reset()
        wp.copy(self.s.x, self.start)
        wp.copy(self.s.rest, self.rest0)
        wp.copy(self.t.previous, self.pose0)
        for field in (
            self.s.peak,
            self.s.v,
            self.t.spinner,
            self.t.loads,
            self.t.wrench,
        ):
            field.zero_()
        self.components()

    def advance(self, stop):
        s, t = self.s, self.t
        h = self.dt / self.steps
        t.loads.zero_()
        wp.launch(motion, (self.num, 2), inputs=[t, 1.0 / self.dt, self.edges])
        wp.launch(crossings, self.links, inputs=[s, t])
        if self.fingers is not None:
            self.fingers.begin(self.dt)
        self.cut.advance(self.edges, radius=EDGE, sweep_samples=5, points=s.samples)
        for k in range(self.steps):
            s.force.zero_()
            s.bucket.fill_(-1)
            s.ceiling.zero_()
            wp.launch(scatter, self.shape, inputs=[s])
            wp.launch(stress, self.links, inputs=[s, t, h])
            wp.launch(volume, (self.num, len(self.cells)), inputs=[s])
            if self.fingers is None:
                wp.launch(support, self.links, inputs=[s, t, (k + 1.0) / self.steps])
            else:
                self.fingers.apply(self, (k + 1.0) / self.steps)
            wp.launch(contact, self.shape, inputs=[s, t, (k + 1.0) / self.steps])
            wp.launch(integrate, self.shape, inputs=[s, t, h])
        if self.fingers is not None:
            self.fingers.end()
        wp.launch(update, (self.num, 2), inputs=[t, s.peak, stop])
