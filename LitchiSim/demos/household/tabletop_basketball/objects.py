"""Surface meshes for the pivot, flexible spring, stitched net and ball."""

import numpy as np
import trimesh as tm

from demos.household.bead_sweeping.tools import panels, rounded
from litchisim.render.ovrtx.workshop import tube, verts

from .court import BLACK, BLUE, GOLD, LINE, RED, SILVER, TANGERINE, TEAL
from .net import RADIUS
from .scene import CUP, GAUGE, LEAF, PIVOT, RAD, TAB, WIDTH, circle, compression, spring


def launch(sc, angles):
    sc.parent = sc.anchor(sc.m.body("lever").id)

    def bar(a, b, w, h, col):
        delta = np.array(b) - a
        theta = np.arctan2(delta[2], delta[0])
        c, s = np.cos(theta), np.sin(theta)
        part = tm.creation.box(extents=[np.linalg.norm(delta), w, h])
        v = (
            part.vertices @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            + (np.array(a) + b) / 2
        )
        sc.mesh(v, part.faces, col)

    bar([0, 0, -0.0056], [0.096, 0, 0.037], 0.024, 0.007, BLUE)
    bar([0.091, 0, 0.04], [0.17, 0, 0.04], 0.024, 0.006, BLUE)
    bar([LEAF, 0, -0.0045], [LEAF, 0, 0.021], 0.016, 0.005, BLUE)
    sc.disk([LEAF, 0, -0.0045], 0.004, 0.019, SILVER, axis="y")
    sc.disk([0.0, 0, 0], 0.0072, 0.032, BLUE, "", axis="y")
    sc.disk(CUP - [0, 0, 0.0025], 0.025, 0.005, TEAL, "", n=80)
    for dz in [0.0007, 0.002]:
        ring = circle(CUP + [0, 0, dz], 0.018, 70)
        sc.mesh(*tube(np.vstack((ring, ring[0])), 0.002, 14), BLUE, "", smooth=True)
    # The toroidal seat follows the lip's collision centreline.
    ring = circle(CUP + [0, 0, 0.005], 0.018, 70)
    sc.mesh(*tube(np.vstack((ring, ring[0])), 0.0024, 16), BLUE, "", smooth=True)
    sc.disk(CUP - [0, 0, 0.0001], 0.012, 0.0002, GOLD, n=52)
    rounded(sc, TAB * 1000, [36, 32, 7.6], 4.5, RED, bevel=1.65)
    for j in range(5):
        rounded(sc, TAB * 1000 + [j * 5 - 10, 0, 3.72], [1.9, 23, 0.55], 0.9, TANGERINE)
    stand = sc.anchor(sc.m.body("court").id)
    _, shape = spring()
    x = np.linspace(0, 1, len(shape))
    attr = None
    for i, a in enumerate(angles):
        line = np.c_[x * LEAF * np.cos(a), x * 0, -0.0065 - shape * compression(a)]
        # The leaf is seated under the follower.
        v = line[:, None] + np.array(
            [
                [0, -WIDTH / 2, 0],
                [0, WIDTH / 2, 0],
                [0, WIDTH / 2, -GAUGE],
                [0, -WIDTH / 2, -GAUGE],
            ]
        )
        if attr is None:
            attr = sc.geo(
                None, panels(len(x), 4, caps=True), SILVER, "metal", stand
            ).GetPointsAttr()
        attr.Set(verts(v.reshape(-1, 3) + PIVOT), i)


def stitches(sc, poses, net):
    # Evaluate the centreline of each flex edge directly in the frame of the cabinet.
    parent = sc.anchor(sc.m.body("court").id)
    sides = 7
    angle = np.arange(sides) * 2 * np.pi / sides
    a, b = net.net.edges.T
    f = panels(2, sides)
    faces = (f[None] + np.arange(len(a))[:, None, None] * 2 * sides).reshape(-1, 3)
    mesh = sc.geo(None, faces, LINE, "", parent)
    point = mesh.GetPointsAttr()
    for k, q in enumerate(poses):
        knots = net.points(q)
        u = knots[b] - knots[a]
        u /= np.linalg.norm(u, axis=1)[:, None]
        v = np.cross(u, [0.323, 0.672, 0.146])
        v /= np.linalg.norm(v, axis=1)[:, None]
        w = np.cross(u, v)
        profile = RADIUS * (
            np.cos(angle)[:, None] * v[:, None] + np.sin(angle)[:, None] * w[:, None]
        )
        rope = knots[net.net.edges][:, :, None, :] + profile[:, None]
        point.Set(verts(rope.reshape(-1, 3)), k)


def basketball(sc):
    sc.parent = sc.anchor(sc.m.body("ball").id)
    leather = (0.848, 0.136, 0.012)
    sc.finishes[leather, ""] = (0.012, {"maps": "mould", "rough": 0.55})
    ball = tm.creation.icosphere(radius=RAD, subdivisions=5)
    sc.mesh(ball.vertices, ball.faces, leather, "", smooth=True)
    t = np.linspace(0, np.pi * 2, 161)
    c, s = np.cos(t), np.sin(t)
    curves = [np.c_[c, s, c * 0], np.c_[c * 0, s, c]]
    for sign in [-1, 1]:
        q = np.c_[c, 0.39 + 0.56 * s**2, s]
        q[:, 1] *= sign
        curves.append(q / np.linalg.norm(q, axis=1)[:, None])
    for line in curves:
        sc.mesh(
            *tube(line * (RAD - 0.00039), 0.000583, 10), BLACK, "rubber", smooth=True
        )
