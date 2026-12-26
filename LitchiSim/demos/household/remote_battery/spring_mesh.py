"""Stamped terminal in the recess of each bay. All dimensions in metres."""

import numpy as np

from litchisim.render.ovrtx.workshop import verts

from .terminal import NECK, NEG, PEEN, STANDOFF, STATIONS, D, R, W, Y, Z, face, outline

NICKEL = (0.64, 0.65, 0.67)
SPRING = (0.90, 0.576, 0.20)


def surface(n, m, closed=True):
    """Connect consecutive rings. Each ring has m perimeter points."""
    a = np.arange((n - 1) * m)
    b = np.where(a % m == m - 1, a - m + 1, a + 1)
    sides = np.vstack([np.c_[a, b, b + m], np.c_[a, b + m, a + m]])
    if not closed:
        return sides
    i = np.arange(1, m - 1)
    cap = np.c_[i * 0, i, i + 1]
    return np.vstack([sides, cap[:, ::-1], cap + (n - 1) * m])


def foil(depth):
    # A closed sheet with a front, back and sheared edges. The bearing faces
    # at the ends do not move when the middle of the spring deflects.
    front, span = outline(depth)
    x = front[:, None] + np.array([0.0, 0.0, -D, -D])
    z = np.tile(np.array([-1, 1, 1, -1]) * W / 2, (len(x), 1))
    y = np.broadcast_to(span[:, None], x.shape)
    return np.stack([x, y, z], axis=2)


def seat_mesh(sc, i):
    sign = 1 - 2 * i
    direction = np.array([sign, sign, 1])
    parent = sc.anchor(sc.m.body("remote").id)
    co = sc.anchor(sc.m.body("leaf" + str(i)).id)
    rings = face(sign)
    # The renderer and MuJoCo use the very same points of the contact head.
    sc.mesh(
        rings.reshape(-1, 3),
        surface(*rings.shape[:2])[:, ::-1],
        NICKEL,
        "metal",
        co,
        smooth=True,
    )
    blade = sc.geo(
        None, surface(len(STATIONS) + 2, 4)[:, ::-1], SPRING, "satin", parent
    )
    # A rough plated surface retains a broad reflection inside the dark well.
    shader = (
        sc.coat(SPRING, "satin").GetSurfaceOutput().GetConnectedSource()[0].GetPrim()
    )
    shader.GetAttribute("inputs:metallic").Set(0.34)
    shader.GetAttribute("inputs:roughness").Set(0.42)
    # Swaged neck. Match the foot to the actual local surface, so no portion
    # of the stud gets buried in the spring when its curvature changes.
    n = 32
    a = np.arange(n) * 2 * np.pi / n
    stud = sc.geo(None, surface(2, n)[:, ::-1], NICKEL, "metal", parent)
    # The reverse of a peened contact has a rolled rim and a central dimple.
    rear = sc.geo(None, surface(7, n)[:, ::-1], NICKEL, "metal", parent)
    radii = np.array([0.94, 0.94, 0.88, 0.79, 0.53, 0.40, 0.29])[:, None] * 0.001
    outer_y = radii * np.cos(a)
    outer_z = radii * np.sin(a)
    for frame, q in enumerate(sc.poses):
        depth = q[65 + i]
        metal = foil(depth)
        r = 0.00084
        y = r * np.cos(a)
        z = r * np.sin(a)
        seat = np.interp(y, metal[:, 0, 1], metal[:, 0, 0])
        x = np.full(n, NEG - depth - NECK)
        neck = np.vstack([np.c_[x, y, z], np.c_[seat, y, z]])
        inner = NEG - depth - STANDOFF - D
        rolled = np.broadcast_to(
            inner - PEEN * np.array([0, 0.43, 0.82, 1, 1, 0.8, 0.49])[:, None],
            outer_y.shape,
        ).copy()
        rolled[0] = np.interp(outer_y[0], metal[:, 0, 1], metal[:, 2, 0])
        head = np.stack([rolled, outer_y, outer_z], axis=2).reshape(-1, 3)
        for geo, points in [(blade, metal.reshape(-1, 3)), (stud, neck), (rear, head)]:
            pos = (points + [0.0, Y, Z + R]) * direction
            geo.GetPointsAttr().Set(verts(pos), frame)
