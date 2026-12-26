"""Drawing kit of the render: a ``Prop`` is one object made of rounded boxes, rods, turned parts and cables (SI metres)."""
from __future__ import annotations

import numpy as np
from pxr import UsdGeom
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import matrix, set_points, write_mesh
from litchisim.render.ovrtx.solids import Part, box_uv, creased, lathe, rounded_box, tube, unit


def placed(at=(0.0, 0.0, 0.0), yaw=0.0, pitch=0.0, roll=0.0) -> np.ndarray:
    """4x4 pose at ``at``, turned in degrees about x, then y, then z."""
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True).as_matrix()
    pose[:3, 3] = at
    return pose


def facet_uv(part) -> Part:
    """Separate corners, projected along the direction of their triangle, so none straddles two projections."""
    v = part.v[part.f]
    flat = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    v = v.reshape(-1, 3)
    return Part(v, np.arange(len(v)).reshape(-1, 3), part.n[part.f].reshape(-1, 3), box_uv(v, np.repeat(flat, 3, 0)))


def smooth_normals(v, f):
    """One area-weighted normal per place, across seams too, so that cut ends are shaded as if rounded over."""
    place = np.unique(np.round(v, 6), axis=0, return_inverse=True)[1].ravel()
    face = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return unit(np.stack([np.bincount(place[f].ravel(), np.repeat(face[:, k], 3)) for k in range(3)], 1))[place]


def soft_tube(points, radius, sides) -> Part:
    part = tube(points, radius, sides)
    return part._replace(n=smooth_normals(part.v, part.f))


def spline(points, n):
    """``n`` points on a smooth curve through the given ones."""
    points = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return CubicSpline(s, points)(np.linspace(0, s[-1], n))


def rounded_outline(z0, z1, radius, edge):
    """Heights and radii of a closed cylinder with rounded rims."""
    a = np.linspace(0, np.pi / 2, 5)
    rise, rim = edge * (1 - np.cos(a)), radius - edge * (1 - np.sin(a))
    return np.r_[z0, z0 + rise, z1 - rise[::-1], z1], np.r_[0.0, rim, rim[::-1], 0.0]


class Prop:
    """Parts of one object in its own frame. ``pose`` is a 4x4 matrix, or one per frame."""

    def __init__(self, stage, palette, path, pose=np.eye(4)):
        self.stage, self.palette, self.path, self.count = stage, palette, path, 0
        self.prim = UsdGeom.Xform.Define(stage, path)
        op = self.prim.AddTransformOp()
        if np.ndim(pose) == 2:
            op.Set(matrix(pose))
        else:
            for frame, sample in enumerate(pose):
                op.Set(matrix(sample), frame)

    def child(self, name, pose=np.eye(4)):
        return Prop(self.stage, self.palette, f"{self.path}/{name}", pose)

    def show(self, visible):
        """Show the object on the frames where ``visible`` is true; each change is held from half a frame before."""
        attribute, shown = self.prim.CreateVisibilityAttr(), False
        attribute.Set(UsdGeom.Tokens.invisible, -1.0)
        for frame, value in enumerate(visible):
            if value != shown:
                attribute.Set(UsdGeom.Tokens.inherited if value else UsdGeom.Tokens.invisible, frame - 0.5)
                shown = value

    def mesh(self, part, material, tile=1.0):
        """Add (points, triangles, normals, coordinates) in a material or the palette's material of that name."""
        self.count += 1
        look = self.palette[material] if isinstance(material, str) else material
        return write_mesh(self.stage, f"{self.path}/part_{self.count:03d}", *part, look, tile=tile)

    def moving(self, parts, material):
        """One mesh that deforms: a ``Part`` per frame, all with the same triangles."""
        mesh = self.mesh(parts[0], material)
        for frame, part in enumerate(parts):
            set_points(mesh, part.v, part.n, frame)

    def box(self, lo, hi, material, radius=0.001, tile=0.12):
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return self.mesh(facet_uv(rounded_box(hi - lo, (lo + hi) / 2, radius)), material, tile)

    def turned(self, z, r, material, centre=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), sections=48, tile=0.12):
        """Revolve the outline of heights ``z`` and radii ``r`` about ``axis``."""
        x, y, up = unit(np.asarray(axis, float))
        turn = Rotation.from_quat([-y, x, 0.0, 1.0 + up]).as_matrix()                   # shortest turn from +z
        outline = lathe(np.c_[r, z], sections).moved(centre, turn)
        return self.mesh(facet_uv(creased(outline.v, outline.f)), material, tile)

    def rod(self, centre, radius, height, material, axis=(0.0, 0.0, 1.0), edge=0.0008):
        outline = rounded_outline(-height / 2, height / 2, radius, min(edge, height / 5, radius / 3))
        return self.turned(*outline, material, centre, axis, 40)

    def cable(self, points, radius, material, sides=10):
        return self.mesh(soft_tube(points, radius, sides), material)

    def cord(self, points, radius, material, n=60, sides=10):
        """A cable on a smooth curve through a few points."""
        return self.cable(spline(points, n), radius, material, sides)
