"""Surface meshes for the pivot, flexible spring, stitched net and ball."""

import numpy as np
import trimesh as tm
from pxr import Gf, UsdGeom
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import set_points
from litchisim.render.ovrtx.solids import (
    Part,
    grid_faces,
    rounded_box,
    tube,
    unit,
)

from .court import disk, slab
from .finishes import baked, fractal, mix, ramp
from .net import RADIUS, N
from .scene import (
    CUP,
    GAUGE,
    HOOP,
    LEAF,
    PIVOT,
    RAD,
    RIM,
    TAB,
    WIDTH,
    circle,
    compression,
    spring,
)

LAY = 0.0030  # one strand pitch of the cord


def launch(sc, angles):
    body = sc.body("lever")

    def add(finish, *parts):
        sc.add(finish, *parts, parent=body)

    def bar(a, b, width, height):
        delta = np.subtract(b, a)
        c, s = delta[[0, 2]] / np.hypot(delta[0], delta[2])
        turn = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        solid = rounded_box([np.linalg.norm(delta), width, height], radius=0.0009)
        return solid.moved(np.add(a, b) / 2, turn)

    add("navy", bar([0, 0, -0.0056], [0.096, 0, 0.037], 0.024, 0.007),
        bar([0.091, 0, 0.04], [0.17, 0, 0.04], 0.024, 0.006),
        bar([LEAF, 0, -0.0045], [LEAF, 0, 0.021], 0.016, 0.005),
        disk([0, 0, 0], 0.0072, 0.032, "y"))
    add("steel", disk([LEAF, 0, -0.0045], 0.004, 0.019, "y"))
    add("teal", disk(CUP - [0, 0, 0.0025], 0.025, 0.005, bevel=0.0008))
    # The last torus follows the lip's collision centreline.
    add("navy", *(tube(circle(CUP + [0, 0, z], 0.018, 90), r, 18, closed=True)
                  for z, r in ((0.0007, 0.002), (0.002, 0.002), (0.005, 0.0024))))
    add("yellow", disk(CUP, 0.012, 0.0004, bevel=0.0001))
    add("red", slab(TAB, [0.036, 0.032, 0.0076], 0.0045, 0.00165))
    add("tangerine", *(slab(TAB + [0.005 * j - 0.010, 0, 0.00372], [0.0019, 0.023, 0.0008],
                            0.0009, 0.0003) for j in range(5)))
    leaf(sc, angles)


def leaf(sc, angles):
    """The spring steel strip, bent by the recorded lever angle."""
    _, shape = spring()
    x = np.linspace(0, 1, len(shape))
    side = np.array([[-1, 0], [1, 0], [1, -1], [-1, -1]]) * [WIDTH / 2, GAUGE]
    mesh = None
    for i, a in enumerate(angles):
        # The leaf is seated under the follower.
        line = np.c_[x * LEAF * np.cos(a), 0 * x, -0.0065 - shape * compression(a)] + PIVOT
        t = unit(np.gradient(line, axis=0))
        up = np.c_[-t[:, 2], t[:, 1], t[:, 0]]
        rail = line[:, None] + np.pad(side, ((0, 0), (1, 0)))
        across = np.tile([0.0, 1, 0], (len(x), 1))
        v = np.concatenate([rail[:, [k, (k + 1) % 4]] for k in range(4)]).reshape(-1, 3)
        n = np.repeat(np.concatenate([up, across, -up, -across]), 2, axis=0)
        if mesh is None:
            f = grid_faces(len(x), 2)
            f = np.concatenate([f + 2 * len(x) * k for k in range(4)])
            uv = np.tile(np.c_[np.repeat(x * LEAF, 2), np.tile([0, WIDTH], len(x))], (4, 1))
            mesh = sc.add("steel", Part(v, f, n, uv), parent=sc.body("court"))
        set_points(mesh, v, n, i)


def stitches(sc, poses, net):
    """Every cord between two knots, a knot over each crossing and the eyes that carry the net."""
    body = sc.body("court")
    a, b = net.net.edges.T
    sides = 12
    turn = np.linspace(0, 2 * np.pi, sides + 1)
    ring = np.dstack([np.cos(turn), np.sin(turn)])[0]
    length = net.net.rest_lengths_m
    # Cords lie on a tapered sleeve, so the way out of the hoop is a steady reference.
    out = unit((net.rest[a] + net.rest[b]) / 2 * [1, 1, 0] - HOOP * [1, 1, 0])
    f = grid_faces(2, sides + 1)[None] + 2 * (sides + 1) * np.arange(len(a))[:, None, None]
    uv = np.zeros((len(a), 2, sides + 1, 2))
    uv[:, 1, :, 0] = length[:, None] / LAY
    uv[..., 0] += np.linspace(0, 7, len(a))[:, None, None]
    uv[..., 1] = turn / (2 * np.pi)
    mesh = None
    for i, q in enumerate(poses):
        knots = net.points(q)
        t = unit(knots[b] - knots[a])
        side = unit(np.cross(t, out))
        frame = np.stack([np.cross(side, t), side], 1)
        n = np.einsum("kj,ejd->ekd", ring, frame)
        v = knots[np.c_[a, b]][:, :, None] + RADIUS * n[:, None]
        n = np.repeat(n[:, None], 2, axis=1)
        v, n = v.reshape(-1, 3), n.reshape(-1, 3)
        if mesh is None:
            mesh = sc.add("cord", Part(v, f.reshape(-1, 3), n, uv.reshape(-1, 2)), parent=body)
        set_points(mesh, v, n, i)

    # An overhand knot on the outer side of each crossing, clear of the ball.
    s = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    bend = np.c_[0.32 * np.sin(3 * s), np.sin(s) + 1.7 * np.sin(2 * s), np.cos(s) - 1.7 * np.cos(2 * s)]
    knot = tube(bend * 0.00072, 0.00072, 10, closed=True)
    knot = knot._replace(uv=knot.uv / [LAY, 2 * np.pi * 0.00072])
    rng = np.random.default_rng(29)
    moves = []
    for j in range(N, len(net.rest)):
        path = f"{body}/Knot{j}"
        move = UsdGeom.Xform.Define(sc.stage, path).AddTranslateOp()
        away = net.rest[j] - HOOP
        spin = Rotation.from_euler("xz", [rng.uniform(0, 2 * np.pi), np.arctan2(away[1], away[0])])
        shift = unit(away * [1, 1, 0]) * 0.0003
        sc.add("cord", knot.moved(shift, spin.as_matrix()), parent=path)
        moves.append((j, move))
    for i, q in enumerate(poses):
        knots = net.points(q)
        for j, move in moves:
            move.Set(Gf.Vec3d(*map(float, knots[j])), i)

    # The ring carries a wire eye per hanger; the cords are tied off just below it.
    eyes, ties = [], []
    s = np.linspace(0, np.pi, 24)
    for a in np.arange(N) * 2 * np.pi / N:
        turned = Rotation.from_euler("z", a).as_matrix()
        path = np.c_[0 * s, 0.0033 * np.cos(s), -0.0024 - 0.0043 * np.sin(s)]
        eyes.append(tube(path, 0.00065, 12).moved(HOOP + turned @ [RIM, 0, 0], turned))
        ties.append(knot.moved(HOOP + turned @ [RIM - 0.0018, 0, -0.0068], turned))
    sc.add("enamel", *eyes, parent=body)
    sc.add("cord", *ties, parent=body)


@baked("ball")
def ball_maps():
    """Lookup tables: u runs from the black channel to the open cover, v from valley to pebble top."""
    rng = np.random.default_rng(7)
    v, u = (np.mgrid[:256, :256] + 0.5) / 256
    v = 1 - v
    cover = ramp(0.40, 0.50, u)[..., None]
    pebble = mix(np.array([0.27, 0.036, 0.006]), np.array([0.62, 0.112, 0.017]), ramp(0, 0.7, v)[..., None])
    channel = np.array([0.013, 0.012, 0.012]) * (1 + 0.1 * fractal((256, 256), (9, 9), rng))[..., None]
    rough = mix(0.36, 0.62 - 0.17 * ramp(0.3, 1, v), cover[..., 0])
    return dict(color=mix(channel, pebble, cover), rough=rough)


def basketball(sc):
    """A moulded rubber ball. Its pebbles and channels are cut inward from the contact sphere."""
    s = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    x, z = np.cos(s), np.sin(s)
    seams = [np.c_[x, z, 0 * x], np.c_[0 * x, z, x]]
    seams += [np.c_[x, sign * (0.39 + 0.56 * z**2), z] for sign in (-1, 1)]
    ball = tm.creation.icosphere(subdivisions=8)
    p = unit(ball.vertices)
    seam = cKDTree(unit(np.vstack(seams))).query(p, workers=-1)[0] * RAD
    # Pebbles are the cells between scattered seeds.
    rng = np.random.default_rng(19)
    count = 7600
    k = np.arange(count) + 0.5
    polar, turn = np.arccos(1 - 2 * k / count), np.pi * (1 + 5**0.5) * k
    seeds = np.c_[np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)]
    seeds = unit(seeds + rng.normal(0, 0.17 * np.sqrt(4 * np.pi / count), seeds.shape))
    size = rng.uniform(0.82, 1.0, count)
    near, cell = cKDTree(seeds).query(p, 2, workers=-1)
    gap = (near[:, 1] - near[:, 0]) * RAD
    pebble = ramp(0, 0.00042, gap) * size[cell[:, 0]]
    lip = ramp(0.00062, 0.0022, seam)
    pebble *= 0.25 + 0.75 * lip
    depth = 0.000075 * (1 - pebble) + 0.00012 * (1 - lip)
    depth += 0.00036 * ramp(0.00082, 0.00048, seam)
    ball.vertices = p * (RAD - depth)[:, None]
    uv = np.c_[np.clip(seam / 0.0015, 0.01, 0.99), np.clip(pebble, 0.01, 0.99)]
    sc.look("ball", **ball_maps(sc.maps), specular=0.45)
    sc.add("ball", Part(ball.vertices, ball.faces, ball.vertex_normals, uv), parent=sc.body("ball"))
