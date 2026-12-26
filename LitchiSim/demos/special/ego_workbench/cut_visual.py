"""Procedural kitchen, utensils and cut surfaces for recorded section states."""
from __future__ import annotations

import math

import numpy as np


_STEEL = (0.75, 0.79, 0.82, "metal")
_EDGE = (0.95, 0.96, 0.97, "metal")
_DARK = (0.10, 0.12, 0.13, "rubber")
_PORCELAIN = (0.97, 0.96, 0.92, "ceramic")


def _rings(g, points, color, cap=False):
    """Connect counterclockwise loops from base to top."""
    rings = np.asarray(points)
    m, n, _ = rings.shape
    i = np.arange(n * (m - 1))
    j = np.where(i % n == n - 1, i + 1 - n, i + 1)
    faces = np.vstack((np.stack((i, j, j + n), 1), np.stack((i, j + n, i + n), 1)))
    if cap:
        end = np.arange(1, n - 1)
        top = np.stack((np.zeros_like(end), end, end + 1), 1)
        faces = np.vstack((faces, top[:, ::-1], top + n * (m - 1)))
    g.mesh(rings.reshape(-1, 3), faces, color)


def _lathe(g, xy, profile, color):
    theta = np.arange(72) * math.tau / 72
    base = np.stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)), 1)
    _rings(g, [r * base + (*xy, z) for r, z in profile], color)


def _bowl(g, xy, radius, rim, porcelain=False):
    r, h = radius, rim
    finish = _PORCELAIN if porcelain else _STEEL
    foot = 0.009
    _lathe(g, xy, [
        (r * 0.64, 0), (r * 0.87, 0.006), (r * 0.96, 0.018), (r, h - 0.003),
        (r * 1.02, h - 0.003), (r * 1.02, h), (r * 0.98, h),
        (r * 0.94, 0.019), (r * 0.88, foot), (0.016, foot),
    ], finish)
    g.cylinder((*xy, 0), (*xy, foot), 0.019, finish)
    if not porcelain:
        _lathe(g, xy, [(r * 0.7, foot), (r * 0.72, foot + 0.0007), (r * 0.74, foot)], _EDGE)


def _knife(g, tip, meat):
    """A single bevel, distal tip, full tang and riveted handle."""
    height = 0.070 if meat else 0.046
    toe = 0.098 if meat else 0.082
    heel = -0.078 if meat else -0.068
    shoulder = -0.086 if meat else -0.077
    lip = 0.015
    gauge = 0.0026
    spine = [(heel, lip), (toe, lip)]
    if meat:
        spine.extend([(toe + 0.005, height - 0.006), (toe, height)])
    else:
        spine.extend([(toe + 0.024, height - 0.007), (toe + 0.010, height - 0.004)])
    spine.extend([(shoulder, height), (shoulder, height - 0.019), (heel, height - 0.026)])
    sheet = [tip + (0, y, z) for y, z in spine]
    _rings(g, [sheet, np.asarray(sheet) + (gauge, 0, 0)], _STEEL, cap=True)
    bevel = [(0, heel, 0), (0, heel, lip), (gauge, heel, lip)]
    _rings(g, [tip + bevel, tip + bevel + (0, toe - heel, 0)], _EDGE, cap=True)
    h = tip[2] + height - 0.009
    cx = tip[0] + gauge / 2
    theta = np.arange(16) * math.tau / 16
    shape = np.stack((0.011 * np.cos(theta), np.zeros_like(theta), 0.014 * np.sin(theta)), 1)
    y0 = tip[1] + shoulder
    sections = [(0, 0.82), (0.006, 0.95), (0.051, 0.88), (0.098, 1.0), (0.108, 0.86), (0.110, 0.73)]
    _rings(g, [shape * r + (cx, y0 - y, h) for y, r in sections],
           (0.27, 0.14, 0.10, "wood") if meat else _DARK, cap=True)
    g.cylinder((cx, y0 + 0.003, h), (cx, y0 - 0.007, h), 0.013, _STEEL)
    for pin in (0.021, 0.059, 0.091):
        g.cylinder((cx - 0.0107, y0 - pin, h), (cx + 0.0107, y0 - pin, h),
                   0.0026, (0.86, 0.76, 0.57, "metal"))


def _lime(g, pivot, width, height, angle, stock=False):
    """pivot is the lower edge of the leading face in the section solver."""
    c, s = math.cos(angle), math.sin(angle)
    axis = np.array((c, 0.0, -s))
    up = np.array((s, 0.0, c))
    radius = height * 0.5
    face = pivot + radius * up
    back = face - width * axis
    g.cylinder(back, face, radius, "#51801b")
    for sign, base in ((1, face), (-1, back)):
        if stock and sign < 0:
            continue
        normal = sign * axis
        g.cylinder(base - normal * 0.00055, base, radius + 0.00008, "#91ab34")
        g.cylinder(base, base + 0.00015 * normal, radius * 0.92, "#f5f4c2")
        # Individual juice vesicle segments, separated by a fine pith membrane.
        for j in range(9):
            theta = (j + np.linspace(0.045, 0.955, 6)) * math.tau / 9
            arc = np.outer(np.sin(theta), up)
            arc[:, 1] += np.cos(theta)
            rr = radius * (0.81 + 0.015 * math.sin(3 * j))
            wedge = np.vstack((arc[2] * 0.0018, arc * rr))
            tri = np.array([[0, i, i + 1] for i in range(1, 6)])
            g.mesh(base + wedge + normal * 0.00024, tri if sign > 0 else tri[:, ::-1],
                   ("#c7d667", "#d2e67d", "#dae988")[j % 3])


def _pork(g, left, right, z, height, tray=None):
    """A mildly irregular lean section with a pale subcutaneous fat seam."""
    contour = np.array([
        (-0.80, 0), (0.83, 0), (0.98, 0.11), (1.0, 0.55), (0.93, 0.81), (0.75, 0.93),
        (0.34, 1), (-0.21, 0.95), (-0.47, 0.98), (-0.81, 0.88), (-0.98, 0.73),
        (-1, 0.24), (-0.94, 0.08),
    ])
    xs = np.linspace(left, right, 17)
    rings = []
    for i, x in enumerate(xs):
        yy = 0.028 * contour[:, 0] * (0.97 + 0.03 * np.sin(175 * x + 3 * contour[:, 1]))
        zz = height * contour[:, 1] * (0.96 + 0.04 * np.cos(230 * x - 93 * yy))
        if i == 0 or i == len(xs) - 1:
            yy *= 0.95
            zz *= 0.90
        rings.append(np.stack((np.full_like(yy, x), yy, z + zz), 1))
    rings = np.array(rings)
    if tray is not None:
        origin, angle = tray
        c, s = math.cos(angle), math.sin(angle)
        rings = rings @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + origin
    _rings(g, rings, "#c86065" if tray is None else "#b65a61", cap=True)
    skin = rings[:, 4:7]
    seam = skin[:, 1] + (0, 0, 0.00015)
    top = 0.27 * seam + 0.73 * skin[:, 0]
    bottom = 0.40 * seam + 0.60 * skin[:, 2]
    ids = np.arange(0, len(xs) * 2 - 2, 2)
    faces = np.vstack((np.stack((ids, ids + 1, ids + 2), 1), np.stack((ids + 2, ids + 1, ids + 3), 1)))
    g.mesh(np.stack((top, bottom), 1).reshape(-1, 3), faces, "#f9d3b6")
    if tray is not None:
        return
    for x, sign in ((left, -1), (right, 1)):
        t = np.linspace(0.0, 1.0, 8)
        y = -0.022 + t * 0.041
        h = height * (0.71 - 0.5 * t + 0.057 * np.sin(x * 100 + 12 * t))
        line = np.stack((np.full_like(y, x + sign * 0.00009), y, z + h), 1)
        g.line(line, 0.00044, "#ebb4a3")

def _butcher_block(g, center, top):
    # Cross grain on a turned end-grain block.
    wood = (0.51, 0.30, 0.17, "wood")
    _lathe(g, center, [(0.115, 0), (0.126, 0.010), (0.128, top - 0.004),
                       (0.126, top), (0.123, top)], wood)
    _lathe(g, center, [(0.127, 0.021), (0.128, 0.022), (0.128, 0.029), (0.127, 0.030)], _STEEL)
    g.cylinder((*center, 0.001), (*center, top - 0.0001), 0.125, (0.75, 0.52, 0.30, "wood"))
    theta = np.arange(96) * math.tau / 96
    for j in range(23):
        r = 0.005 * (j + 1.0) + 0.0008 * math.sin(2.8 * j)
        polar = r + 0.0009 * np.sin(4 * theta + j * 0.31) + 0.0007 * np.sin(8 * theta)
        base = np.stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)), 1)
        _rings(g, [(polar[:, None] - d) * base + (*center, top)
                   for d in (0.0, 0.0004 + 0.0003 * (j % 3))],
               (0.62, 0.41, 0.23, "wood"))


def _lime_station(g, top):
    # Wipe-clean board with a molded edge, drain mat and bowls of fresh fruit.
    g.box((0.036, 0, top / 2), (0.264, 0.210, top), "#e8dfb1")
    for y in (-0.096, 0.096):
        g.box((0.036, y, top), (0.25, 0.0014, 0.0002), "#d1c78e")
    for x in (-0.089, 0.161):
        g.box((x, 0, top), (0.0014, 0.193, 0.0002), "#d1c78e")
    for x in (-0.078, 0.150):
        g.box((x, 0, 0.004), (0.018, 0.212, 0.008), _DARK)
    xy = (-0.170, 0.012)
    _bowl(g, xy, 0.070, 0.059, porcelain=True)
    for j in range(7):
        a = j * math.pi / 3
        ring = 0.044 if j < 6 else 0
        x = xy[0] + ring * math.cos(a)
        y = xy[1] + ring * math.sin(a)
        z = 0.050 + 0.009 * math.sin(3.9 * j)
        skin = [(0.022 * math.cos(t), z + 0.025 * math.sin(t)) for t in np.linspace(-1.49, 1.49, 24)]
        _lathe(g, (x, y), skin, ("#4c791c", "#629122", "#7b991d")[j % 3])
        g.sphere((x, y, z + 0.024), (0.003, 0.003, 0.002), "#8a8d31")
    g.box((0.234, 0.009, 0.003), (0.115, 0.205, 0.006), _STEEL)
    for j in range(15):
        g.box((0.234, 0.009 + 0.012 * (j - 7), 0.006), (0.088, 0.004, 0.0002), _DARK)
    # A halved lime left on the board, outside the knife sweep.
    _lime(g, np.array((-0.078, 0.059, top)), 0.010, 0.041, math.pi / 2)


def _meat_station(g, top):
    _butcher_block(g, (-0.016, 0.0), top)
    _bowl(g, (0.209, 0.0), 0.095, 0.060)
    # A steel ramp under the block guides the strips over the bowl rim.
    g.mesh([(0.110, -0.033, top - 0.001), (0.128, -0.033, top - 0.026),
            (0.128, 0.033, top - 0.026), (0.110, 0.033, top - 0.001)],
           [(0, 1, 2), (0, 2, 3)], _STEEL)
    # Rear reserve tray and trimmed pieces.
    _bowl(g, (-0.218, -0.012), 0.068, 0.065)
    for j in range(11):
        a = j * math.pi * 2 / 7
        r = 0.038 if j < 7 else 0.019
        p = (-0.218 + r * math.cos(a), -0.012 + r * math.sin(a), 0.035 if j < 7 else 0.052)
        _pork(g, -0.008, 0.008, 0.0, 0.019, tray=(p, a + 0.30))


def draw(task, state, g):
    meat = task == "N0546"
    top = 0.082 if meat else 0.018
    g.box((0, 0, -0.024), (1.30, 1.30, 0.048), (0.60, 0.64, 0.65, "metal"))
    if meat:
        g.camera((0.227, 0.412, 0.700), (0.041, 0.0, 0.076), fov=31)
        _meat_station(g, top)
    else:
        g.camera((0.162, -0.310, 0.435), (0.012, 0.0, 0.040), fov=29)
        _lime_station(g, top)
    heel, face, h = (float(state[name]) for name in ("heel", "face", "height"))
    # Shoulder stop and a pair of padded jaws represent the anchored heel.
    depth = 0.056 if meat else h
    g.box((heel - 0.006, 0, top + 0.35 * h), (0.012, depth + 0.012, 0.70 * h), _DARK)
    for side in (-1, 1):
        g.box((heel + 0.001, side * (depth / 2 + 0.002), top + 0.31 * h),
              (0.009, 0.006, 0.62 * h), _DARK)
    if meat:
        _pork(g, heel, face, top, h)
    else:
        _lime(g, np.array((face, 0, top)), face - heel, h, 0.0, stock=True)
    for width, x, _, z, _, angle, _ in state["pieces"]:
        if width == 0.0:
            width, z = 0.004, -2.0
        if meat:
            _pork(g, x - width, x, top + z, h)
        else:
            _lime(g, np.array((x, 0, top + z)), width, h, angle)
    _knife(g, np.asarray(state["tool"]) + (0, 0, top), meat)
