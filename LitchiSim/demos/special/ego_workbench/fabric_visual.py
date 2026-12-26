"""Procedural surfaces, sewing details and tooling for the fabric tasks.

This module consumes read-only world snapshots during offline playback.
"""

from functools import lru_cache
import math

import numpy as np


_STEEL = (0.67, 0.72, 0.76, "metal")
_DARK = (0.11, 0.15, 0.19, "rubber")
_TEAL = "#29676d"
_INK = "#704a37"
_PURPLE = (0.39, 0.18, 0.35, "cloth")
_ROSE = (0.65, 0.34, 0.56, "cloth")
_LILAC = (0.89, 0.74, 0.86, "cloth")
_ECRU = (0.89, 0.86, 0.76, "cloth")


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-9)


@lru_cache(None)
def _quads(rows, cols, wrap=False):
    """Triangle grid with the column tangent crossed into the row tangent."""
    k = np.arange(rows * cols).reshape(rows, cols)
    if wrap:
        k = np.column_stack((k, k[:, :1]))
    a, b, c, d = [i.ravel() for i in (k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1])]
    return np.stack((a, b, c, a, c, d), axis=1).reshape(-1, 3)


def _tube(g, pts, radius, color, axis=(0, 0, 1), sides=8):
    """Single tubular mesh, including long cords and stitched welts."""
    pts = np.asarray(pts)
    tangent = _unit(np.gradient(pts, axis=0))
    u = _unit(np.cross(tangent, axis))
    v = np.cross(tangent, u)
    theta = np.arange(sides) * (math.tau / sides)
    shell = u[:, None] * np.cos(theta)[None, :, None]
    shell += np.sin(theta)[None, :, None] * v[:, None]
    g.mesh((pts[:, None] + shell * radius).reshape(-1, 3),
           _quads(len(pts), sides, True), color)


def _tool(g, xyz, jaw, kind, tint=_TEAL):
    """Compact end effector. The commanded point is between the two pads."""
    x, y, z = xyz
    yarn = kind == "yarn"
    height = 0.065 if yarn else 0.035
    pad = (0.060 - 0.016 * jaw) if yarn else (0.019 - 0.012 * jaw)
    head = z + height
    width = 0.146 if yarn else 0.058
    span = 0.032 if yarn else 0.046
    # Grip across the narrow dimension of the bag, leaving the second ball
    # and the folded handles clear while the open fingers descend.
    def point(y_coord, z_coord):
        return (x + y_coord - y, y, z_coord) if yarn else (x, y_coord, z_coord)

    def box(center, dims, color):
        size = (dims[1], dims[0], dims[2]) if yarn else dims
        g.box(point(center[1], center[2]), size, color)

    for sign in (-1, 1):
        y_tip = y + sign * pad
        box((x, y_tip, z + 0.006), (span, 0.006, 0.018), _DARK)
        box((x, y_tip + 0.005 * sign, z + height / 2),
              (span * 0.70, 0.006, height), _STEEL)
        box((x, y_tip, head), (0.026, 0.016, 0.012), _DARK)
    box((x, y, head + 0.011), (0.035, width, 0.017), tint)
    box((x, y, head + 0.020), (0.030, width * 0.92, 0.003), _STEEL)
    g.cylinder((x, y, head + 0.021), (x, y, head + 0.038), 0.014, _DARK)
    g.cylinder((x, y, head + 0.034), (x, y, head + 0.040), 0.011, _STEEL)
    for sign in (-1, 1):
        screw = y + sign * width * 0.34
        g.cylinder(point(screw, head + 0.021), point(screw, head + 0.023), 0.003, _DARK)
    box((x, y - width / 2, head + 0.011), (0.015, 0.002, 0.005),
          (0.45, 0.93, 0.74, "emissive") if jaw > 0.25 else "#eba340")


def _smooth(points, count):
    """Uniform Catmull-Rom interpolation along the first material axis."""
    u = np.linspace(0, len(points) - 1, count)
    k = np.minimum(u.astype(int), len(points) - 2)
    t = (u - k).reshape(-1, 1, 1)
    ext = np.pad(points, ((1, 1), (0, 0), (0, 0)), mode="edge")
    a, b, c, d = ext[k], ext[k + 1], ext[k + 2], ext[k + 3]
    return b + 0.5 * t * ((c - a) + t * ((2*a - 5*b + 4*c - d) + t * (-a + 3*b - 3*c + d)))


def _striped(g, p):
    # Alternating knit bands are assigned in material space, so the print
    # stretches, turns over and wrinkles together with the simulated mesh.
    faces = _quads(*p.shape[:2]).reshape(len(p)-1, -1, 3)
    for i, color in enumerate((_PURPLE, _LILAC)):
        g.mesh(p.reshape(-1, 3), faces[i::2].reshape(-1, 3), color)
    for edge in (p[:, 0], p[:, -1], p[-1]):
        _tube(g, edge, 0.0016, _ROSE, axis=(1, 0, 0) if len(edge) == len(p) else (0, 0, 1))


def _garment(g, s):
    g.camera((0.285, -0.655, 0.773), (0.042, -0.015, 0.043), 35)
    g.box((0, 0, -0.025), (1.65, 1.18, 0.050), "#abc0b5")
    # A recessed folding board with alignment marks and flush crease rail.
    x = float(s["offset"])
    g.box((x, 0, 0.0007), (0.396, 0.482, 0.0014), "#d3dfd6")
    for sign in (-1, 1):
        g.box((x + sign * 0.174, 0, 0.0016), (0.002, 0.454, 0.0004), "#829b99")
        for i in range(-4, 5):
            length = 0.014 if i % 2 == 0 else 0.008
            g.box((x + sign * (0.174 + length / 2), i * 0.05, 0.0016),
                  (length, 0.002, 0.0004), "#77918d")
        g.box((x + sign * 0.161, 0, 0.003), (0.024, 0.022, 0.004), _STEEL)
    # Pre-aligned torso and tucked sleeves on the lower side of the crease.
    u, v = np.meshgrid(np.linspace(-1, 1, 33), np.linspace(0, 1, 49))
    ripple = 0.0006 * np.sin(5 * u + 13 * v) * np.sin(20 * u)
    front = np.stack((x + 0.15 * u, -0.204 * v, 0.004 + ripple), axis=-1)
    _striped(g, front)
    for sign in (-1, 1):
        _tube(g, [(x + sign * 0.148, -0.10, 0.005), (x + sign * 0.127, -0.153, 0.005),
                  (x + sign * 0.098, -0.199, 0.005)], 0.0015, _PURPLE)
    t = np.linspace(0, np.pi, 36)
    neck = np.stack((x + 0.059 * np.cos(t), -0.203 + 0.044 * np.sin(t), 0.006 + t * 0), 1)
    _tube(g, neck, 0.003, _PURPLE)
    _tube(g, neck + (0, 0.004, 0), 0.001, _ROSE)
    for y in (-0.116, -0.080, -0.044):
        g.cylinder((x, y, 0.004), (x, y, 0.006), 0.004, "#fef1e4")
    active = _smooth(s["q"].reshape(9, 9, 3), 49)
    active = _smooth(active.transpose(1, 0, 2), 33).transpose(1, 0, 2)
    _striped(g, active)
    for i, tool in enumerate(s["tool"]):
        _tool(g, tool, s["jaw"], "hem", ("#49566d", _TEAL)[i])
    # Finished shirts and a small sewing kit establish scale at the edges.
    for i in range(6):
        cx = 0.362 + 0.005 * math.sin(4 * i)
        cy = 0.106 + 0.004 * math.sin(3 * i)
        z = 0.0055 + 0.011 * i
        g.box((cx, cy, z), (0.254, 0.197, 0.0108), _ROSE if i % 2 == 0 else _PURPLE)
        g.box((cx, cy - 0.099, z), (0.244, 0.002, 0.002), _LILAC)
    _striped(g, np.stack((cx + 0.127 * u, cy + (v - 0.5) * 0.197, z + 0.006 + ripple), -1))
    g.box((-0.325, 0.110, 0.006), (0.15, 0.17, 0.012), "#bd966e")
    for i, color in enumerate((_ROSE, _PURPLE, _ECRU, _LILAC)):
        px, py = -0.355 + 0.063 * (i % 2), 0.075 + 0.066 * (i // 2)
        g.cylinder((px, py, 0.012), (px, py, 0.081), 0.012, "#f2ddbc")
        g.cylinder((px, py, 0.017), (px, py, 0.075), 0.022, color)
        g.cylinder((px, py, 0.081), (px, py, 0.082), 0.007, _INK)


def _wool(g, q, r, shade, light):
    """A ball with overlapping windings in three different directions."""
    g.sphere(q, r * 0.968, shade)
    for i, angle in enumerate((0.0, 0.98, 2.14)):
        c, sn = math.cos(angle), math.sin(angle)
        rot = np.array(((c, 0, sn), (0, 1, 0), (-sn, 0, c)))
        t = np.linspace(-1, 1, 410 if i == 0 else 288)
        lon = (18 if i == 0 else 8) * math.pi * t + i * 0.74
        lat = (1.53 if i == 0 else 0.43) * t
        normal = np.stack((np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat),
                           np.sin(lat)), 1) @ rot.T
        _tube(g, q + normal * r * (0.969 + 0.014*i), 0.00129, light if i != 1 else shade,
              axis=normal, sides=5)


def _tote(g, offset, flex):
    cx, cy = -0.145, float(offset)
    t = np.arange(96) * (math.tau / 96)
    # Rounded corners and a puckered binding above four compliant walls.
    x, y = np.cos(t), np.sin(t)
    scale = (x**12 + y**12)**(-1/12)
    x = scale * x * (0.093 + np.where(x < 0, flex[0], flex[1]))
    y = scale * y * (0.132 + np.where(y < 0, flex[2], flex[3]))
    rows = []
    for h in np.linspace(0, 1, 11):
        wave = 0.019 * np.sin(14*t + h) + 0.022 * np.cos(19*t - 2*h) * h
        rows.append(np.stack((cx + x * (1 + wave), cy + y * (1 + wave),
                              h * (0.112 + 0.003*np.cos(8*t))), 1))
    g.mesh(np.vstack(rows), _quads(len(rows), len(t), True), _ECRU)
    g.box((cx, cy, 0.002), (0.177, 0.248, 0.004), _ECRU)
    for i, width in ((10, 0.003), (9, 0.0012), (1, 0.002)):
        _tube(g, np.vstack((rows[i], rows[i][0])), width, "#c0a279")
    for side, j in ((-1, 2), (1, 3)):
        t = np.linspace(0, math.pi, 33)
        y0 = cy + side * (0.133 + flex[j])
        handle = np.stack((cx + 0.057*np.cos(t), y0 + side * 0.035*np.sin(t),
                           0.103 - 0.082*np.sin(t)), 1)
        _tube(g, handle, 0.005, _ECRU, axis=(0, 1, 0))
        for k in (0, -1):
            g.cylinder(handle[k] - (0, 0.005, 0), handle[k] + (0, 0.005, 0), 0.005, _STEEL)


def _knitting(g, s):
    g.camera((0.14, -0.547, 0.790), (-0.019, 0.008, 0.059), 37)
    g.box((0, 0, -0.025), (1.55, 1.04, 0.050), (0.60, 0.39, 0.28, "wood"))
    # Computer desk and felt landing mat. Colour-coded target outlines match
    # the goal coordinates used by the subtask reward.
    g.box((0.058, 0.317, 0.016), (0.224, 0.103, 0.032), _DARK)
    g.box((0.058, 0.321, 0.085), (0.052, 0.024, 0.132), _STEEL)
    g.box((0.058, 0.324, 0.258), (0.528, 0.022, 0.308), _DARK)
    g.box((0.058, 0.311, 0.257), (0.510, 0.003, 0.278), "#253543")
    g.box((0.111, 0.202, 0.008), (0.293, 0.098, 0.016), "#262d33")
    for i in range(3):
        for j in range(13):
            g.box((-0.012 + 0.0205 * j, 0.186 + 0.021 * i, 0.019),
                  (0.0185, 0.019, 0.006), "#485059")
    g.box((0.111, 0.165, 0.019), (0.133, 0.015, 0.006), "#485059")
    g.box((0.146, -0.009, 0.00035), (0.260, 0.313, 0.0007), (0.14, 0.26, 0.28, "cloth"))
    _tote(g, s["offset"], s["rim"])
    colors = (("#a52e36", "#e15152"), ("#d4be97", "#f3e1bd"))
    t = np.linspace(0, math.tau, 52)
    for b in range(2):
        x, y = s["target"][b, :2]
        circle = np.stack((x + 0.056*np.cos(t), y + 0.056*np.sin(t), t * 0 + 0.0017), 1)
        _tube(g, circle, 0.0016, colors[b][1])
        _wool(g, s["q"][b], s["radius"][b], *colors[b])
    _tool(g, s["tool"], s["jaw"], "yarn")
    # Bamboo knitting needles on the unoccupied left side of the table.
    for i in range(2):
        start = (-0.35 + i * 0.028, 0.13, 0.006)
        end = (-0.309 + i * 0.014, -0.126, 0.003)
        g.cylinder(start, end, 0.003, "#e7bd74")
        g.sphere(start, 0.009, "#ac7345")


def draw(task, s, g):
    """Emit one world's physical state with frame-invariant mesh topology."""
    {"E222": _garment, "N0676": _knitting}[task](g, s)
