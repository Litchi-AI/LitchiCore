"""Render-only surfaces of the bottles, the pump and the soap, inside the outlines that ``scene`` and ``fixture`` define.

Lengths are metres in the frame of the body that carries the part, with z = 0 at a bottle's base.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates
from skimage.measure import marching_cubes

from litchisim.render.ovrtx.solids import Part, grid_faces, lathe, merge, smoothstep, tube, unit

RECEIVER_HEIGHT, DONOR_HEIGHT = .102, .158
LABEL_Z, LABEL_WIDTH, LABEL_HEIGHT = .082, .042, .054
NOZZLE_X, OUTLET_Z = .076, -.010            # the outlet in the pump pad's frame


def rolled(points, radii, steps=7):
    """An (r, z) outline whose corners are replaced by arcs of the given radii."""
    points, out = np.asarray(points, float), []
    for i, (p, r) in enumerate(zip(points, radii)):
        if not r or i in (0, len(points) - 1):
            out.append(p[None])
            continue
        a, b = unit(points[i - 1] - p), unit(points[i + 1] - p)
        half = np.arccos(np.clip(a @ b, -1, 1)) / 2
        reach = min(r / np.tan(half), .49 * np.linalg.norm(points[i - 1] - p), .49 * np.linalg.norm(points[i + 1] - p))
        centre = p + unit(a + b) * reach / np.cos(half)
        start, end = p + a * reach - centre, p + b * reach - centre
        sweep = np.arctan2(start[0] * end[1] - start[1] * end[0], start @ end)
        t = np.linspace(0, sweep, steps)[:, None]
        out.append(centre + start * np.cos(t) + np.c_[-start[1], start[0]] * np.sin(t))
    return np.vstack(out)


def turned(outline, height, sections=192, crease=50.):
    """Revolve an outline; the texture runs once around the axis and once over ``height``."""
    part = lathe(outline, sections, crease)
    return part._replace(uv=np.c_[part.uv[:, 0] / (2 * np.pi * np.max(outline, 0)[0]), part.v[:, 2] / height])


def receiver():
    """The travel bottle as one closed solid; the neck carries two thread grooves cut into its outline."""
    r = .014
    outer = rolled([(0, .0012), (.0195, .0010), (.0225, 0), (.0265, 0), (.0265, .075), (r, .091),
                    (r, .0934), (r - .0007, .0940), (r - .0007, .0951), (r, .0957), (r, .0967), (r - .0007, .0973),
                    (r - .0007, .0984), (r, .0990), (r, .102), (.0129, .102)],
                   [0, .002, .001, .0026, .006, .002, *[.0004] * 8, .0010, 0])
    inner = rolled([(.0129, .102), (.0118, .102), (.0118, .091), (.0245, .074), (.0245, .004), (0, .004)],
                   [0, .0010, .003, .006, .0018, 0])
    bore = turned(inner, RECEIVER_HEIGHT)
    clear = np.c_[bore.uv[:, 0], .93 + .05 * bore.uv[:, 1]]     # only the outside is etched: use the map's clear neck
    return merge([turned(outer, RECEIVER_HEIGHT), bore._replace(uv=clear)])


def pool_outline(level):
    """Soap standing on the receiver's floor, with a meniscus; the point count does not depend on ``level``."""
    gap, floor = .00006, .004
    top = max(level, floor + 3 * gap)
    r = np.linspace(.0245 - gap, 0, 40)
    wall = np.array([(0, floor + gap), (.0226, floor + gap), (.0238, floor + 1.5 * gap), (.0245 - gap, top - .3 * (top - floor))])
    rise = min(.0005, .5 * (top - floor))
    return np.vstack([wall, np.c_[r, top + rise * np.exp(-(r[0] - r) / .0011)]])


def donor():
    """The pump bottle as one closed solid."""
    outer = rolled([(0, .0052), (.034, .0044), (.040, .004), (.040, .132), (.037, .144), (.022, .152), (.017, .158), (.016, .158)],
                   [0, 0, .003, .010, .010, .004, .0004, 0])
    inner = rolled([(.016, .158), (.015, .158), (.015, .151), (.035, .140), (.038, .132), (.038, .006), (0, .006)],
                   [0, .0004, .002, .008, .008, .003, 0])
    return merge([turned(outer, DONOR_HEIGHT), turned(inner, DONOR_HEIGHT)])


def fill(level, radius=.0379, floor=.0061):
    """Soap in a pump bottle up to ``level``."""
    r = np.linspace(radius, 0, 60)
    wall = rolled([(0, floor), (radius, floor), (radius, level)], [0, .003, 0])
    return turned(np.vstack([wall[:-1], np.c_[r, level + .0009 * np.exp(-(radius - r) / .0016)]]), DONOR_HEIGHT)


def foot():
    """The 8 mm bumper on the pump bottle's base."""
    return turned(rolled([(0, 0), (.041, 0), (.041, .008), (.0402, .008), (.0402, .0036), (0, .0036)],
                         [0, .0012, .0005, .0002, 0, 0]), DONOR_HEIGHT)


def label():
    """The paper wrapped on the pump bottle's front."""
    r = .04018
    half = LABEL_WIDTH / 2 / r
    a, z = np.meshgrid(np.linspace(-half, half, 49), np.linspace(-.5, .5, 9))
    lift = .0005 * smoothstep((np.abs(a) / half - .9) / .1) * smoothstep((.5 - z - .82) / .18)       # one corner has let go
    n = np.dstack([np.sin(a), -np.cos(a), np.zeros_like(a)])
    v = (r + lift)[..., None] * n + np.dstack([np.zeros_like(a), np.zeros_like(a), LABEL_Z + z * LABEL_HEIGHT])
    return Part(v.reshape(-1, 3), grid_faces(*a.shape), n.reshape(-1, 3), np.c_[(a / half / 2 + .5).ravel(), (z + .5).ravel()])


def collar(ribs=32, sections=32 * 18):
    """The screw closure, its ribs moulded into one skin."""
    outline = rolled([(.0062, .0098), (.0195, .0098), (.0199, .0072), (.0199, -.0080), (.0199, -.0098), (.0165, -.0098)],
                     [0, .0014, .001, 0, .0005, 0])[::-1]
    step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(outline, axis=0), axis=1))]
    s = np.unique(np.r_[step, np.linspace(0, step[-1], 90)])
    r, z = (np.interp(s, step, outline[:, k]) for k in (0, 1))
    angle = np.linspace(0, 2 * np.pi, sections + 1)
    across = (angle * ribs / (2 * np.pi) + .5) % 1 - .5
    rib = np.sqrt(np.clip(1 - (across / .24) ** 2, 0, None))
    ends = np.sqrt(np.clip(1 - np.clip((np.abs(z) - .0068) / .0014, 0, 1) ** 2, 0, None)) * (r > .0196)
    radius = r[:, None] + .0007 * ends[:, None] * rib
    v = np.dstack([radius * np.cos(angle), radius * np.sin(angle), np.repeat(z[:, None], sections + 1, 1)])
    n = np.cross(np.gradient(v, axis=1), np.gradient(v, axis=0))
    n[:, [0, -1]] = n[:, [0, -1]].mean(1, keepdims=True)
    uv = np.dstack(np.broadcast_arrays(angle * .02, s[:, None]))
    return Part(v.reshape(-1, 3), grid_faces(len(s), sections + 1), unit(n).reshape(-1, 3), uv.reshape(-1, 2))


def pump_head(pitch=.25):
    """Pad, spout and nozzle moulded as one piece in the pad's frame; the flat top where the finger lands is unchanged."""
    lo, hi = np.array([-22.5, -17.5, -11.5]), np.array([81.5, 17.5, 5.5])
    x, y, z = np.meshgrid(*[np.arange(a, b, pitch) for a, b in zip(lo, hi)], indexing="ij")

    def plan(px, py, hx, hy, corner):
        qx, qy = np.abs(px) - hx + corner, np.abs(py) - hy + corner
        return np.minimum(np.maximum(qx, qy), 0) + np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - corner

    def extrude(flat, height, half, edge):
        u, w = flat + edge, np.abs(height) - half + edge
        return np.minimum(np.maximum(u, w), 0) + np.hypot(np.maximum(u, 0), np.maximum(w, 0)) - edge

    def blend(a, b, k):
        h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
        return b + (a - b) * h - k * h * (1 - h)
    pad = extrude(plan(x, y, 21, 16, 9), z, 4, 1.6)
    spout = extrude(plan(x - 44, y, 36, 6, 5.5), z + 1, 3, 2.4)
    nozzle = extrude(np.hypot(x - 76, y) - 4, z + 6, 4, .5)
    solid = blend(blend(pad, spout, 4.), nozzle, 1.5)
    solid = np.maximum(solid, z - 4)
    solid = np.maximum(solid, -np.maximum(np.hypot(x - 76, y) - 2.2, z + 5))        # the bore of the jet's radius
    v, f, _, _ = marching_cubes(solid, 0., spacing=(pitch,) * 3, gradient_direction="ascent")
    slope = np.gradient(solid, pitch)
    n = unit(np.stack([map_coordinates(g, v.T / pitch, order=1) for g in slope], 1))
    v = (v + lo) * 1e-3
    flat = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (flat * n[f[:, 0]]).sum() < 0:
        f = f[:, ::-1]
    return Part(v, f, n, v[:, :2])


def stem():
    """The steel shaft under the pad, in its own frame."""
    return turned(rolled([(0, -.014), (.006, -.014), (.006, .014), (0, .014)], [0, .0004, .0004, 0]), .028, 96)


def dip_tube():
    t = np.linspace(0, 1, 40)
    return tube(np.c_[.010 * t ** 2, .004 * t ** 2, .152 - .143 * t], .0022, 24)


def cap():
    """Screw cap of a spare bottle, in its own frame."""
    return turned(rolled([(0, -.006), (.019, -.006), (.019, .006), (0, .006)], [0, .0006, .0016, 0]), .012)


def rope(nodes, radius, sections=28):
    """A stream along ``nodes`` with one radius per node."""
    return tube(nodes, np.maximum(radius, 1e-5), sections)


def beads(points, radii):
    """Water drops sitting on a flat top."""
    s = np.linspace(0, 1, 12)
    outline = np.c_[np.cos(s * np.pi / 2), .42 * np.sin(s * np.pi / 2)]
    drop = lathe(np.vstack([[(0, 0)], outline]), 28)
    parts = []
    for (x, y), r in zip(points, radii):
        parts.append(drop._replace(v=drop.v * r).moved((x, y, .00004)))
    return merge(parts)
