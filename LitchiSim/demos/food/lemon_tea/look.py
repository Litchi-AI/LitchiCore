"""Photographic finishes on the shared workshop's geometry.

``Studio`` keeps the ``Workshop`` building calls and replaces its flat preview colours with OmniSurface finishes:
handled plastic, brushed steel, glaze, wet fruit. Parts without texture coordinates get a box projection in their own
frame, so wear moves with the part. Lights live in a separate environment stage, which the renderer needs.
"""

from pathlib import Path

import numpy as np
import trimesh as tm
from pxr import UsdGeom
from scipy.interpolate import CubicSpline

from litchisim.render.ovrtx.film import new_stage, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import crease_normals, lathe, rounded_box, tube
from litchisim.render.ovrtx.workshop import Workshop, matrix

from . import maps
from .motion import FILM_FPS

TOUCH_SPAN = 0.3  # metres of handled surface covered by one wear tile


class Studio(Workshop):
    def __init__(self, path, n):
        super().__init__(path, n)
        self.s.SetFramesPerSecond(FILM_FPS)
        self.s.SetTimeCodesPerSecond(FILM_FPS)
        path = Path(path)
        self.maps = maps.build(path.parent / (path.stem + "_maps"))
        self.environment = path.with_name(path.stem + "_light.usda")
        self.rig = new_stage(self.environment)

    def save(self):
        self.flush()
        self.s.GetRootLayer().Save()
        self.rig.GetRootLayer().Save()

    # -- materials -------------------------------------------------------------------------

    def omni(self, name, **inputs):
        return omni_surface(self.s, f"/World/Looks/{name}", **inputs)

    def photo(self, name, stem=None, **inputs):
        """A material carried by the ``stem`` colour, normal and roughness maps, as far as they exist."""
        stem = stem or name
        files = dict(diffuse_reflection_color_image=self.maps / f"{stem}.png", geometry_normal_image=self.maps / f"{stem}_n.png",
                     specular_reflection_roughness_image=self.maps / f"{stem}_r.png")
        found = {key: file for key, file in files.items() if file.is_file()}
        return self.omni(name, **(dict(diffuse_reflection_weight=1.0) | found | inputs))

    def coat(self, color, finish):
        key = color, finish
        if key not in self.palette:
            self.palette[key] = self.omni(f"finish{len(self.palette)}", **self.finish(color, finish))
        return self.palette[key]

    def finish(self, color, kind):
        if kind == "glow":
            return dict(diffuse_reflection_weight=0.0, specular_reflection_weight=0.0, emission_weight=1.0,
                        emission_intensity=max(color), emission_color=np.divide(color, max(color)))
        base = dict(diffuse_reflection_weight=1.0, diffuse_reflection_color=color)
        if kind in ("metal", "wire"):
            return base | dict(metalness=1.0, round_edges_radius=0.0004,
                               specular_reflection_roughness_image=self.maps / "metal_r.png")
        if kind == "rubber":
            return base | dict(specular_reflection_weight=0.55, specular_reflection_roughness=0.58, round_edges_radius=0.0004)
        if kind == "matte":
            return base | dict(specular_reflection_weight=0.35, specular_reflection_roughness=0.7)
        shell = dict(coat_weight=0.35, coat_roughness=0.16) if min(color) > 0.5 else {}
        return base | shell | dict(round_edges_radius=0.0005, specular_reflection_roughness_image=self.maps / "touch_r.png")

    # -- meshes ----------------------------------------------------------------------------

    def geo(self, v, f, color, finish, parent, smooth=False):
        """Author static parts with crease-angle normals; animated ones arrive with ``v = None``."""
        if v is None:
            return super().geo(v, f, color, finish, parent, smooth)
        return self.planar(v, f, self.coat(color, finish), TOUCH_SPAN, degrees=32.0 if smooth else 12.0, parent=parent)

    def skin(self, v, f, material, uv=None, *, degrees=32.0, parent=None):
        """A mesh with its own material; ``uv`` is per point, or per corner as ``(faces, 3, 2)``.

        Area-weighted normals keep long walls straight where they meet a small rounded edge.
        """
        self.count += 1
        path = f"{parent or self.parent}/mesh{self.count}"
        return write_mesh(self.s, path, v, f, crease_normals(v, f, degrees), uv, material)

    def planar(self, v, f, material, span, axes=None, offset=(0.0, 0.0), **options):
        """Project texture coordinates along each face's dominant axis, or onto fixed ``axes``, in metres."""
        corner = np.asarray(v)[f]
        if axes is None:
            side = np.abs(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])).argmax(1)
            axes = np.array([[1, 2], [0, 2], [1, 0]])[side]         # the grain of a worktop runs along y
        axes = np.broadcast_to(axes, (len(corner), 2))[:, None].repeat(3, 1)
        uv = np.take_along_axis(corner, axes, 2)
        return self.skin(v, f, material, uv / span + offset, **options)

    def revolve(self, pos, profile, material, height, turns=1.0):
        """A lathed part that wraps ``turns`` textures around the axis and one over ``height``."""
        part = lathe(profile, 128)
        radius, bottom = np.max(profile, 0)[0], np.min(profile, 0)[1]
        uv = np.c_[part.uv[:, 0] / (2 * np.pi * radius) * turns, (part.v[:, 2] - bottom) / height]
        return self.skin(part.v + pos, part.f, material, uv, degrees=35.0)

    # -- plain parts -----------------------------------------------------------------------

    def lathe(self, pos, profile, color, finish=""):
        part = lathe(profile, 96)
        self.mesh(part.v + pos, part.f, color, finish, smooth=True)

    def block(self, centre, size, radius, color, finish=""):
        part = rounded_box(size, centre, radius, 3)
        self.mesh(part.v, part.f, color, finish, smooth=True)

    def ring(self, pos, major, minor, color, finish=""):
        part = tm.creation.torus(major, minor, major_sections=96, minor_sections=10)
        self.mesh(part.vertices + pos, part.faces, color, finish, smooth=True)

    def rod(self, points, radius, color, finish=""):
        """A capped bar along a smooth path."""
        p = np.asarray(points, float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        part = tube(CubicSpline(s, p)(np.linspace(0, s[-1], 64)), radius, 24)
        self.mesh(part.v, part.f, color, finish, smooth=True)

    def node(self, path, position=(0.0, 0.0, 0.0), rotation=np.eye(3)):
        """Start a group; its transform is returned for animation."""
        self.parent = path
        op = UsdGeom.Xform.Define(self.s, path).AddTransformOp()
        op.Set(matrix(rotation, position))
        return op
