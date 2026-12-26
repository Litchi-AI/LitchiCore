"""Geometry of an 18-inch poly combo snow shovel and its two hand grips.

Shovel frame: origin at the centre of the blade lip on the blade's underside, +x towards the lip
(forwards), +z the blade normal, +y to the left. The blade is a curved sheet (flat front, rising back
wall) with low side rims; the shaft leaves the back wall at ``shaft_angle_deg`` above the blade plane
and ends in a D-grip whose crossbar runs along y. Dimensions follow 18-inch poly combo shovels
(True Temper 1627200 / Suncast SC135010: 457 mm x 343 mm blade, 1.26 m overall, 29 mm tube).

``visual_parts`` returns the render meshes; ``collider_mesh`` loads the prebuilt closed union of the
blade, rims, ribs, wear strip and lower shaft used as the MPM boundary.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ShovelSpec:
    blade_width: float = 0.46
    blade_length: float = 0.34
    back_height: float = 0.11
    rim_height: float = 0.045
    thickness: float = 0.005
    shaft_angle_deg: float = 35.0
    shaft_radius: float = 0.015
    shaft_length: float = 0.80        # socket to the D-grip yoke
    dgrip_length: float = 0.13        # yoke to crossbar centre
    dgrip_width: float = 0.125        # crossbar length
    dgrip_radius: float = 0.014
    lower_grip_s: float = 0.42        # lower hand, distance from the socket along the shaft

    def profile(self, n: int = 24) -> np.ndarray:
        """Blade cross-section (x, z) from the lip to the top of the back wall."""
        L, H = self.blade_length, self.back_height
        flat = 0.62 * L
        pts = [(-t * flat, 0.0) for t in np.linspace(0.0, 1.0, n // 2, endpoint=False)]
        r = L - flat                                   # back wall: quarter ellipse to the top
        for a in np.linspace(0.0, 0.5 * math.pi, n // 2 + 1):
            pts.append((-flat - r * math.sin(a), H * (1.0 - math.cos(a))))
        return np.asarray(pts)

    @property
    def shaft_dir(self) -> np.ndarray:
        b = math.radians(self.shaft_angle_deg)
        return np.array([-math.cos(b), 0.0, math.sin(b)])

    @property
    def socket(self) -> np.ndarray:
        x, z = self.profile()[-1]
        return np.array([x + 0.01, 0.0, z - 0.035])

    def shaft_point(self, s: float) -> np.ndarray:
        return self.socket + s * self.shaft_dir

    @property
    def crossbar_center(self) -> np.ndarray:
        return self.shaft_point(self.shaft_length + self.dgrip_length)


def grip_frame(axis_point, axis_dir, roll_deg, flip, axis_in_tcp):
    """Hand TCP pose (in the shovel frame) wrapping a bar along ``axis_dir`` through ``axis_point``.

    The hand's y axis runs along the bar (``flip`` reverses it); ``roll_deg`` turns the palm normal
    (hand +x) about the bar. ``axis_in_tcp`` is the calibrated bar axis in the TCP frame.
    """
    a = np.asarray(axis_dir, float) / np.linalg.norm(axis_dir)
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n1 = np.cross(a, ref)
    n1 /= np.linalg.norm(n1)
    n2 = np.cross(a, n1)
    r = math.radians(roll_deg)
    x = math.cos(r) * n1 + math.sin(r) * n2
    y = -a if flip else a
    z = np.cross(x, y)
    R = np.column_stack((x, y, z))
    p = np.asarray(axis_point, float) - R @ np.asarray(axis_in_tcp, float)
    return p, R


def _sheet(profile_xz, width, thickness):
    """Closed solid: the profile swept along y and thickened symmetrically about the profile."""
    p = np.asarray(profile_xz)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nrm = np.column_stack((-t[:, 1], t[:, 0]))       # in-plane normal
    if nrm[0, 1] < 0:
        nrm = -nrm
    inner, outer = p + 0.5 * thickness * nrm, p - 0.5 * thickness * nrm
    ring = np.concatenate((inner, outer[::-1]))         # closed polygon in (x, z)
    n = len(ring)
    ys = (-0.5 * width, 0.5 * width)
    verts = np.array([(x, y, z) for y in ys for x, z in ring])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, j, n + j), (i, n + j, n + i)]
    cap = trimesh.Trimesh(*_cap(ring), process=False)
    for k, y in enumerate(ys):
        cf = cap.faces[:, ::-1] if k == 0 else cap.faces
        faces += [tuple(f + k * n) for f in cf]
    m = trimesh.Trimesh(verts, np.asarray(faces), process=True)
    trimesh.repair.fix_normals(m)
    m.apply_translation((0.0, 0.0, 0.5 * thickness))      # underside of the flat blade at z = 0
    return m


def _cap(ring):
    """Triangulate a simple polygon (x, z) by ear clipping (returns 3-D verts at y=0 and faces)."""
    pts = [tuple(p) for p in ring]
    idx = list(range(len(pts)))
    area = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in idx)
    sign = 1.0 if area > 0 else -1.0
    faces = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if sign * cross(pts[i0], pts[i1], pts[i2]) <= 1e-12:
                continue
            tri = (pts[i0], pts[i1], pts[i2])
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                q = pts[j]
                if all(sign * cross(tri[m], tri[(m + 1) % 3], q) >= 0 for m in range(3)):
                    inside = True
                    break
            if not inside:
                faces.append((i0, i1, i2))
                idx.pop(k)
                break
    faces.append(tuple(idx))
    verts = np.array([(x, 0.0, z) for x, z in pts])
    return verts, np.array(faces)


def _rim(spec, side):
    """A side rim: a thin plate following the blade profile, ``rim_height`` above it."""
    p = spec.profile()
    top = p + np.array([0.0, spec.rim_height]) * np.linspace(1.0, 0.25, len(p))[:, None]
    ring = np.concatenate((p, top[::-1]))
    _, f = _cap(ring)
    m = _extrude(ring, f, spec.thickness)
    m.apply_translation((0.0, side * (0.5 * spec.blade_width - spec.thickness), 0.0))
    return m


def _extrude(ring, faces, thickness):
    n = len(ring)
    verts = np.array([(x, y, z) for y in (0.0, thickness) for x, z in ring])
    tris = [tuple(f) for f in np.asarray(faces)[:, ::-1]] + [tuple(f + n) for f in np.asarray(faces)]
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, j, n + j), (i, n + j, n + i)]
    m = trimesh.Trimesh(verts, np.asarray(tris), process=True)
    trimesh.repair.fix_normals(m)
    return m


def _tube(a, b, radius, sections=24):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    m = trimesh.creation.cylinder(radius=radius, height=float(np.linalg.norm(d)), sections=sections)
    rot, _ = Rotation.align_vectors([d / np.linalg.norm(d)], [[0.0, 0.0, 1.0]])
    m.apply_transform(_xf(rot.as_matrix(), 0.5 * (a + b)))
    return m


def _xf(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _ribs(spec):
    """Three stiffening ribs on the blade's top face (raised 3 mm), as on poly combo blades."""
    p = spec.profile()
    out = []
    for y in (-0.12, 0.0, 0.12):
        for i in range(len(p) - 1):
            a, b = p[i], p[i + 1]
            if a[0] > -0.05:
                continue
            seg = _tube((a[0], y, a[1] + 0.003), (b[0], y, b[1] + 0.003), 0.0045, 8)
            out.append(seg)
    return trimesh.util.concatenate(out)


def visual_parts(spec: ShovelSpec) -> dict[str, trimesh.Trimesh]:
    """Render meshes keyed by material: blade, wear strip, shaft, grip, collar."""
    blade = trimesh.util.concatenate([_sheet(spec.profile(), spec.blade_width, spec.thickness),
                                      _rim(spec, 1.0), _rim(spec, -1.0), _ribs(spec)])
    strip = trimesh.creation.box((0.03, spec.blade_width - 0.004, 0.0035))
    strip.apply_translation((-0.012, 0.0, 0.0035))
    u = spec.shaft_dir
    s0 = spec.socket
    shaft = _tube(s0 - 0.02 * u, spec.shaft_point(spec.shaft_length), spec.shaft_radius, 32)
    collar = _tube(s0 - 0.03 * u, s0 + 0.13 * u, spec.shaft_radius + 0.004, 32)
    # D-grip: two arms from the yoke to the crossbar ends, and the crossbar
    yoke = spec.shaft_point(spec.shaft_length)
    c = spec.crossbar_center
    w = 0.5 * spec.dgrip_width
    left, right = c + (0.0, w, 0.0), c + (0.0, -w, 0.0)
    grip = trimesh.util.concatenate([
        _tube(yoke - 0.02 * u, yoke + 0.025 * u, spec.shaft_radius + 0.003, 24),
        _tube(yoke + 0.02 * u, left, spec.dgrip_radius * 0.85, 20),
        _tube(yoke + 0.02 * u, right, spec.dgrip_radius * 0.85, 20),
        _tube(left + (0.0, 0.012, 0.0), right - (0.0, 0.012, 0.0), spec.dgrip_radius, 24),
        trimesh.creation.icosphere(2, spec.dgrip_radius).apply_translation(left),
        trimesh.creation.icosphere(2, spec.dgrip_radius).apply_translation(right),
    ])
    return {"blade": blade, "wear_strip": strip, "shaft": shaft, "collar": collar, "grip": grip}


def collider_mesh(spec: ShovelSpec) -> trimesh.Trimesh:
    """Load the prebuilt union of blade, rims, ribs, wear strip and lower shaft (``tools/build_collider.py``)."""
    path = Path(__file__).resolve().parents[3] / "data/runtime/shovel_snow/shovel_collider.npz"
    with np.load(path, allow_pickle=False) as data:
        if json.loads(str(data["specification"])) != asdict(spec):
            raise ValueError("shovel geometry changed; regenerate the collider with tools.build_collider")
        return trimesh.Trimesh(data["vertices"], data["faces"], process=False)


__all__ = ["ShovelSpec", "collider_mesh", "grip_frame", "visual_parts"]
