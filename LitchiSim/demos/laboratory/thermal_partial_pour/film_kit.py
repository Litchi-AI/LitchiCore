"""What the laboratory set and the shot share: placed solids, printed labels and small texture tiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pxr import UsdShade
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from litchisim.render.finish import normal_map, save_map
from litchisim.render.ovrtx.film import write_mesh
from litchisim.render.ovrtx.solids import Part, box_uv, crease_normals, grid_faces, lathe, rounded_box, tube
from litchisim.render.ovrtx.usd import set_mdl_surface


def rotation(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


def font(size):
    return ImageFont.load_default(size=size)


# ---------------------------------------------------------------- outlines and surfaces


def fillet(points, radius, steps=5):
    """Round the interior corners of a polyline. ``radius`` is one value or one per point."""
    p = np.asarray(points, float)
    out = [p[:1]]
    for before, corner, after, r in zip(p, p[1:], p[2:], np.broadcast_to(radius, len(p))[1:]):
        a, b = before - corner, after - corner
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        d = min(r, 0.49 * la, 0.49 * lb)
        t = np.linspace(0, 1, steps if d > 0 else 1)[:, None]
        out.append(corner + (1 - t) ** 2 * a / la * d + t**2 * b / lb * d)
    return np.vstack([*out, p[-1:]])


def sheet(points, uv) -> Part:
    """A (rows, columns, 3) grid of points as one surface; its normals are left to ``Builder.mesh``."""
    return Part(points.reshape(-1, 3), grid_faces(*points.shape[:2]), None, uv.reshape(-1, 2))


def curved_card(radius, z0, z1, width, azimuth, steps=24) -> Part:
    """A printed patch wrapped around a wall whose radius is constant or a function of height."""
    u, w = np.meshgrid(np.linspace(0, 1, steps), np.linspace(0, 1, 12))
    z = z0 + w * (z1 - z0)
    r = radius(z) if callable(radius) else np.full_like(z, radius)
    a = azimuth + (u - 0.5) * width / r
    return sheet(np.dstack([r * np.cos(a), r * np.sin(a), z]), np.dstack([u, w]))


# ---------------------------------------------------------------- texture maps


def grain(rng, shape):
    return rng.standard_normal(shape).astype(np.float32)


def enlarged(values, shape):
    return np.asarray(Image.fromarray(values).resize(shape[::-1], Image.Resampling.BICUBIC))


def noise(rng, shape, cells, octaves):
    """Smooth noise within -1..1; ``cells`` counts its coarsest features down the image."""
    total = sum(0.5**k * enlarged(grain(rng, (cells * 2**k, cells * 2**k * shape[1] // shape[0])), shape) for k in range(octaves))
    return total / np.abs(total).max()


def save_normals(path, height, strength) -> Path:
    """A normal map rounded down; to the nearest level, flat areas would tilt the other way and darken the film a little."""
    return save_map(path, normal_map(height, strength=strength) - 0.5 / 255)


def blurred(image, radius):
    """An 8-bit drawing as a softened 0..1 array."""
    return np.asarray(image.filter(ImageFilter.GaussianBlur(radius)), np.float32) / 255


# ---------------------------------------------------------------- builder


class Builder:
    """Adds OmniPBR and OmniGlass looks, and solids that wear them, below the prim ``root``."""

    def __init__(self, stage, root, maps: Path):
        self.stage, self.root, self.maps, self.looks = stage, root, maps.resolve(), {}
        self.maps.mkdir(parents=True, exist_ok=True)

    def _look(self, name, model, inputs):
        look = self.looks[name] = UsdShade.Material.Define(self.stage, f"{self.root}/Looks/{name}")
        set_mdl_surface(look, f"{look.GetPath()}/Surface", f"{model}.mdl", model, inputs)

    def pbr(self, name, color=(0.5, 0.5, 0.5), rough=0.5, metal=0.0, *, albedo=None, rough_map=None, normal=None, tile=None,
            **inputs):
        """``tile`` (metres) projects the maps in object space instead of using texture coordinates."""
        maps = dict(diffuse_texture=albedo, reflectionroughness_texture=rough_map, normalmap_texture=normal)
        inputs.update({key: path for key, path in maps.items() if path})
        if rough_map:
            inputs["reflection_roughness_texture_influence"] = 1.0
        if tile:
            inputs.update(project_uvw=True, texture_scale=(1 / tile, 1 / tile))
        self._look(name, "OmniPBR", dict(diffuse_color_constant=color, reflection_roughness_constant=rough,
                                         metallic_constant=metal, **inputs))
        if albedo:  # set_mdl_surface tags maps without "color" in their name as plain data
            shader = UsdShade.Shader.Get(self.stage, f"{self.root}/Looks/{name}/Surface")
            shader.GetInput("diffuse_texture").GetAttr().SetColorSpace("sRGB")

    def glass(self, name, ior=1.5, tint=(1.0, 1.0, 1.0), **inputs):
        """A solid dielectric; ``tint`` multiplies every crossing of its surface."""
        self._look(name, "OmniGlass", dict(glass_color=tint, reflection_color=(1.0, 1.0, 1.0), thin_walled=False, depth=0.0,
                                           glass_ior=ior, frosting_roughness=0.0, **inputs))

    def finish_maps(self):
        """Small tiles for object-space projection: moulded texture and smudged gloss."""
        rng, shape = np.random.default_rng(21), (1024, 1024)
        fine = grain(rng, shape)
        save_normals(self.maps / "moulded_n.png", gaussian_filter(fine, 1.4) * 3, 0.10)
        smudge = 0.5 * noise(rng, shape, 7, 4) + 0.12 * fine / 3
        save_map(self.maps / "satin_r.png", 0.36 + 0.10 * smudge)
        save_map(self.maps / "gloss_r.png", 0.22 + 0.10 * smudge)

    def label(self, name, size, lines, rough=0.5, *, paper=(0.95, 0.95, 0.92), band=None, ink=(0.08, 0.09, 0.12)):
        """A look printed with plain laboratory text. ``lines`` holds (x, y, text, height) in pixels."""
        paper, ink, band = (c and tuple(int(255 * v) for v in c) for c in (paper, ink, band))
        image = Image.new("RGB", size, paper)
        draw = ImageDraw.Draw(image)
        if band:
            draw.rectangle((0, 0, size[0], size[1] * 0.2), fill=band)
        draw.rectangle((3, 3, size[0] - 4, size[1] - 4), outline=ink, width=2)
        for x, y, text, height in lines:
            draw.text((x, y), text, font=font(height), fill=ink)
        self.pbr(name, rough=rough, albedo=save_map(self.maps / f"{name}.png", blurred(image, 0.5)))

    def mesh(self, path, part, look, *, at=(0, 0, 0), turn=None, crease=35.0):
        """Place a part. Normals are weighted by area again, so a long wall stays flat right up to its small fillet."""
        v = part.v if turn is None else part.v @ turn.T
        v = v + np.asarray(at, float)
        n = crease_normals(v, part.f, crease)
        return write_mesh(self.stage, f"{self.root}/{path}", v, part.f, n, part.uv, self.looks[look])

    def box(self, path, lo, hi, look, radius=0.0015, *, turn=None, pivot=None, tile=None):
        """A rounded box between two corners, turned about ``pivot`` (its centre by default)."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        centre = (lo + hi) / 2
        pivot = centre if pivot is None else np.asarray(pivot, float)
        part = rounded_box(hi - lo, centre - pivot, radius, steps=1)
        if tile:
            part = part._replace(uv=box_uv(part.v + pivot, part.n) / tile)
        return self.mesh(path, part, look, at=pivot, turn=turn)

    def cylinder(self, path, at, radius, height, look, axis="z", edge=0.0006, sections=64):
        h = height / 2
        part = lathe(fillet([(0, -h), (radius, -h), (radius, h), (0, h)], min(edge, 0.4 * radius, 0.4 * h), 4), sections)
        return self.mesh(path, part, look, at=at, turn={"z": None, "x": rotation("y", 90), "y": rotation("x", -90)}[axis])

    def quad(self, path, corners, look):
        """One textured card; corners run counter-clockwise from the image's lower left."""
        square = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
        return self.mesh(path, Part(np.asarray(corners), np.array([[0, 1, 2], [0, 2, 3]]), None, square), look)

    def cable(self, path, points, radius, look, samples=12):
        """A round cable whose centre line passes smoothly through ``points``."""
        knots = np.arange(len(points))
        line = CubicHermiteSpline(knots, points, np.gradient(np.asarray(points, float), axis=0))
        return self.mesh(path, tube(line(np.linspace(0, knots[-1], samples * knots[-1] + 1)), radius), look, crease=80)
