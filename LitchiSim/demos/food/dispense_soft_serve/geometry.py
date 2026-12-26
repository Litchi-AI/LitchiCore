"""Small solids of the soft-serve machine and shop that ``litchisim.render.ovrtx.solids`` does not cover."""
from __future__ import annotations

import numpy as np

from litchisim.render.ovrtx.solids import Part, creased, rounded_box, unit

# Rotations of parts built along +z: to run along world +x, or to face the robot (-x) with local x to its right.
ALONG_X = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
FACING_ROBOT = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])


def box(lo, hi, radius=.002) -> Part:
    """A rounded box between two corners, textured by world position so that adjoining boards run through."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    part = rounded_box(hi-lo, (lo+hi)/2, radius)
    a, b, c = part.v[part.f].transpose(1, 0, 2)
    axis = np.empty(len(part.v), int)
    axis[part.f.T] = np.abs(np.cross(b-a, c-a)).argmax(1)
    row = np.arange(len(part.v))
    return part._replace(uv=np.c_[part.v[row, (axis+1) % 3], part.v[row, (axis+2) % 3]])


def fillet(points, radii, steps=5):
    """Round the interior corners of an open polyline with quadratic arcs."""
    points = np.asarray(points, float)
    out = [points[:1]]
    for before, corner, after, radius in zip(points, points[1:], points[2:], radii[1:]):
        a, b = before-corner, after-corner
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        cut = min(radius, .49*la, .49*lb)
        t = np.linspace(0, 1, steps if cut > 0 else 1)[:, None]
        out.append(corner+cut*((1-t)**2*a/la+t**2*b/lb))
    return np.concatenate([*out, points[-1:]])


def rounded_rect(width, height, radius, steps=8):
    """Counter-clockwise outline of a rounded rectangle centred on the origin."""
    x, y = width/2-radius, height/2-radius
    a = np.linspace(0, np.pi/2, steps)
    return np.concatenate([np.c_[cx+radius*np.cos(a+t), cy+radius*np.sin(a+t)]
                           for cx, cy, t in ((x, y, 0), (-x, y, np.pi/2), (-x, -y, np.pi), (x, -y, 1.5*np.pi))])


def prism(outline, z0, z1, bevel, steps=4) -> Part:
    """Extrude a convex counter-clockwise outline from z0 to z1 with rounded rims."""
    outline = np.asarray(outline, float)
    edge = unit(np.roll(outline, -1, 0)-outline)
    out = np.c_[edge[:, 1], -edge[:, 0]]
    before = np.roll(out, 1, 0)
    mitre = (out+before)/(1+(out*before).sum(1, keepdims=True))
    a = np.linspace(0, np.pi/2, steps+1)
    inset, rise = bevel*(1-np.sin(a)), bevel*(1-np.cos(a))
    rings = [np.c_[outline-mitre*d, np.full(len(outline), z)]
             for d, z in zip(np.r_[inset, inset[::-1]], np.r_[z0+rise, z1-rise[::-1]])]
    count, sides = len(outline), len(rings)
    here = np.arange(count)
    ahead = (here+1) % count
    walls = [np.r_[np.c_[here, ahead, ahead+count], np.c_[here, ahead+count, here+count]]+k*count for k in range(sides-1)]
    bottom, top = count*sides, count*sides+1
    caps = [np.c_[np.full(count, bottom), ahead, here], np.c_[np.full(count, top), here+count*(sides-1), ahead+count*(sides-1)]]
    return creased(np.vstack([*rings, rings[0].mean(0), rings[-1].mean(0)]), np.concatenate(walls+caps))
