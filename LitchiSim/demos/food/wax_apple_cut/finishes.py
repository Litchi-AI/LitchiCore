"""Baked maps and OmniSurface finishes for the recorded cut.

Every map is written beside the set layer and referenced relative to it. Textures sit in material coordinates, so
peel, flesh and knife marks travel with the recorded meshes. Points, triangles and poses are never authored.
"""
from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, UsdGeom, UsdShade, Vt
from scipy import fft
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import ConvexHull, cKDTree
import trimesh

from litchisim.render.ovrtx.film import omni_surface, vec3
from litchisim.render.ovrtx.solids import box_uv, crease_normals, smoothstep, unit

ROOMS = Path(__file__).resolve().parents[3] / 'data/runtime/sets/home_rooms'
ATLAS = 4096                                    # peel in the upper half, the two cut faces side by side below
WINDOW = .09                                    # metres across one cut face tile


def noise(seed, shape, scale):
    """Tileable unit-variance noise with a Gaussian spread of ``scale`` (rows, columns) pixels."""
    white = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
    rows, columns = fft.fftfreq(shape[0])[:, None] * scale[0], fft.rfftfreq(shape[1])[None] * scale[1]
    soft = fft.irfft2(fft.rfft2(white, workers=-1) * np.exp(-2 * np.pi ** 2 * (rows ** 2 + columns ** 2)), shape, workers=-1)
    return ((soft - soft.mean()) / soft.std()).astype(np.float32)


def srgb(linear):
    linear = np.clip(linear, 0, 1)
    return np.where(linear < .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)


def linear(rgb):
    rgb = np.asarray(rgb, float) / 255
    return np.where(rgb < .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def ramp(x, stops, colours):
    return np.stack([np.interp(x, stops, c) for c in np.transpose(colours)], -1).astype(np.float32)


def relief(height, texel):
    """OpenGL normal map of a height in metres; ``texel`` is the size of a pixel in metres (rows, columns)."""
    down, right = np.gradient(height, *np.broadcast_to(texel, 2))
    return .5 + .5 * unit(np.dstack([-right, down, np.ones_like(height)]))


class Finishes:
    """Materials below ``/World/Finish`` and the maps they read."""

    def __init__(self, stage, folder):
        self.stage, self.folder = stage, Path(folder)
        (self.folder / 'maps').mkdir(exist_ok=True)

    def save(self, name, pixels):
        """Colours arrive linear when named ``color`` and are stored as sRGB; other maps stay raw."""
        pixels = srgb(pixels) if 'color' in name else np.clip(pixels, 0, 1)
        Image.fromarray(np.round(pixels * 255).astype(np.uint8)).save(self.folder / f'maps/{name}.png', compress_level=1)
        return Path(f'maps/{name}.png')

    def copy(self, source):
        shutil.copyfile(source, self.folder / 'maps' / source.name)
        return Path('maps') / source.name

    def surface(self, name, **inputs):
        material = omni_surface(self.stage, f'/World/Finish/{name}', **dict(diffuse_reflection_weight=1.) | inputs)
        shader = UsdShade.Shader(self.stage.GetPrimAtPath(f'/World/Finish/{name}/Surface'))
        for slot in shader.GetInputs():
            if slot.GetTypeName() == Sdf.ValueTypeNames.Asset:
                slot.Set(Sdf.AssetPath('./' + slot.Get().path))
        return material

    def photographed(self, name, texture, tint=(1., 1., 1.), gloss=.6, **inputs):
        """A scanned surface of the room library, tinted."""
        stem = ROOMS / f'textures/{texture}/{texture}'
        colour = linear(np.asarray(Image.open(f'{stem}_diff_2k.jpg').convert('RGB').resize((1024, 1024), Image.LANCZOS)))
        return self.surface(name, diffuse_reflection_color_image=self.save(f'{name}_color', colour * tint),
                            geometry_normal_image=self.copy(Path(f'{stem}_nor_gl_2k.jpg')),
                            specular_reflection_roughness_image=self.copy(Path(f'{stem}_rough_2k.jpg')),
                            specular_reflection_weight=gloss, **inputs)

    def handled(self, name, colour, rough, spread=.05, grain=0., **inputs):
        """A plain solid with uneven gloss from handling and, with ``grain`` in metres, a fine surface texture."""
        shape, seed = (1024, 1024), sum(map(ord, name))
        wear = .6 * noise(seed, shape, (55, 55)) + .4 * noise(seed + 1, shape, (3, 24))
        if grain:
            inputs['geometry_normal_image'] = self.save(f'{name}_normal', relief(grain * noise(seed + 2, shape, (1.6, 1.6)), .12 / 1024))
        return self.surface(name, diffuse_reflection_color=colour, specular_reflection_weight=1.,
                            specular_reflection_roughness_image=self.save(f'{name}_rough', rough + spread * wear), **inputs)

    # Recorded meshes -------------------------------------------------------------------------------------------------

    def over(self, mesh):
        return UsdGeom.Mesh(self.stage.OverridePrim(mesh.GetPath()))

    @staticmethod
    def bind(prim, material):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    @staticmethod
    def st(mesh, uv, time=None):
        interpolation = UsdGeom.Tokens.faceVarying if np.ndim(uv) == 3 else UsdGeom.Tokens.vertex
        var = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, interpolation)
        value = Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(np.reshape(uv, (-1, 2)), np.float32))
        var.Set(value) if time is None else var.Set(value, time)

    def solid(self, mesh, materials, classify=None, tile=.12, angle=38.):
        """Crease normals, metric coordinates and one material per face class on a rigid recorded mesh.

        ``classify`` maps the mean display colour and the corners of each triangle to indices into ``materials``.
        """
        v = np.asarray(mesh.GetPointsAttr().Get(0), float)
        f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(0)).reshape(-1, 3)
        layer, n = self.over(mesh), crease_normals(v, f, angle)
        layer.CreateNormalsAttr().Set(vec3(n.reshape(-1, 3)))
        layer.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        flat = np.repeat(unit(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])), 3, 0)
        self.st(layer, box_uv(v[f].reshape(-1, 3), flat).reshape(-1, 3, 2) / tile)
        label = np.zeros(len(f), int)
        if classify is not None:
            label = classify(np.asarray(mesh.GetDisplayColorPrimvar().Get(), float)[f].mean(1), v[f])
        for i, material in enumerate(materials):
            faces = np.flatnonzero(label == i)
            if len(faces) == len(f):
                self.bind(layer.GetPrim(), material)
            elif len(faces):
                subset = UsdShade.MaterialBindingAPI.Apply(layer.GetPrim()).CreateMaterialBindSubset(
                    material.GetPrim().GetName(), Vt.IntArray.FromNumpy(faces.astype(np.int32)))
                self.bind(subset.GetPrim(), material)

    def robot(self, base):
        """Painted shells, satin hands, rubber pads and dark fittings, told apart by the colours of the CAD."""
        painted = self.handled('Shell', (.58, .57, .545), .34, .05, 2e-6, coat_weight=.25, coat_roughness=.12)
        hand = self.handled('Hand', (.42, .425, .43), .36, .05, 2e-6, metalness=.35)
        rubber = self.handled('Rubber', (.022, .023, .025), .62, .05, 9e-6)
        fitting = self.handled('Fitting', (.030, .031, .033), .42, .06, 3e-6)
        metal = self.handled('Flange', (.46, .46, .45), .33, .05, metalness=1.)
        stand = self.handled('Stand', (.115, .118, .115), .50, .05, 9e-6)

        def arm(colour, _):
            return np.where(colour.min(1) > .93, 0, np.where(colour.min(1) > .5, 1, 2))

        for prim in base.GetPrimAtPath('/World').GetChildren():
            name = prim.GetName()
            if not name.startswith('robot'):
                continue
            mesh = UsdGeom.Mesh.Get(base, prim.GetPath().AppendChild('Geometry'))
            if 'sharpa' in name:
                pad = np.asarray(mesh.GetDisplayColorPrimvar().Get())[:, 0].mean() < .5
                self.solid(mesh, [rubber if pad else hand])
            elif name == 'robot_dual_arm_base':
                self.solid(mesh, [stand], tile=.3)
            else:
                self.solid(mesh, [painted, metal, fitting], arm)

    def knife(self, mesh):
        """Ground steel whose bevel follows the lower edge of the recorded blade, and a dark wooden grip."""
        v = np.asarray(mesh.GetPointsAttr().Get(0), float)
        shape, low, size = (1024, 2816), np.array([-.104, -.034]), np.array([.209, .076])
        y = low[0] + size[0] * (np.arange(shape[1]) + .5) / shape[1]
        z = low[1] + size[1] * (1 - (np.arange(shape[0])[:, None] + .5) / shape[0])
        grip = np.asarray(mesh.GetDisplayColorPrimvar().Get())[:, 0] < .3
        blade = v[~grip][:, 1:]
        hull = blade[ConvexHull(blade).vertices]                                # counterclockwise: heel to tip is the lower side
        hull = np.roll(hull, -np.lexsort(hull.T[::-1])[0], 0)
        edge = np.interp(y, *hull[:hull[:, 0].argmax() + 1].T)
        ground = smoothstep((.0019 - (z - edge)) / .0004)
        lines = noise(5, shape, (260, 1.4))
        smudge = noise(6, shape, (70, 120)) + .5 * noise(7, shape, (14, 60))
        # The grip colour ends on a ragged row of triangles, so the texture draws the joint straight.
        joint = (v[grip, 1].max() + v[~grip, 1].min()) / 2
        metal = smoothstep((y - joint) / .0003 + .5) * np.ones_like(z)
        tilt = relief(5e-8 * lines, .074e-3) + ground[..., None] * [0, -.10, 0]
        bright = (.52 + .008 * lines + .010 * smudge + .20 * ground)[..., None] * [.97, .99, 1.]
        steel = self.surface(
            'Steel', metalness_image=self.save('blade_metal', metal), diffuse_reflection_color_image=self.save(
                'blade_color', np.where(metal[..., None] > .5, bright, [.040, .017, .010])),
            specular_reflection_weight=1., geometry_normal_image=self.save('blade_normal', tilt),
            specular_reflection_roughness_image=self.save('blade_rough', .33 + .012 * lines + .030 * smudge - .16 * ground))
        wood = self.photographed('Grip', 'walnut_veneer', (.17, .11, .085), .8, coat_weight=.35, coat_roughness=.2)
        self.solid(mesh, [steel, wood], lambda _, corner: (corner[..., 1].max(1) < joint - .004).astype(int), angle=30.)
        f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(0)).reshape(-1, 3)
        held = (v[f][..., 1].max(1) < joint - .004)[:, None, None]
        layer = self.over(mesh)
        self.st(layer, np.where(held, v[f][..., [2, 1]] / .25, (v[f][..., 1:] - low) / size))
        # The scan splits each flat into a few large facets. Shade them as the one ground plane they stand for.
        n = np.asarray(layer.GetNormalsAttr().Get(), float).reshape(-1, 3, 3)
        facet = unit(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]))[:, 0]
        flat = (np.abs(facet) > .93) & (v[f][..., 1].min(1) > -.006)
        n[flat] = np.sign(facet[flat])[:, None, None] * [1, 0, 0]
        layer.GetNormalsAttr().Set(vec3(n.reshape(-1, 3)))

    def board(self, mesh):
        """The board's own grain and coordinates under a honey oil finish, with the scores of past cuts."""
        source = mesh.GetPrim().GetParent().GetPrimAtPath('Looks/Material/Albedo').GetAttribute('inputs:file').Get()
        shape = (ATLAS, ATLAS)
        grain = np.asarray(Image.open(source.resolvedPath).convert('RGB').resize(shape, Image.BICUBIC))
        grain = linear(grain).mean(-1).astype(np.float32)
        grain /= grain.mean()
        xyz, normal = np.asarray(mesh.GetPointsAttr().Get(0)), np.asarray(mesh.GetNormalsAttr().Get(0))
        uv = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').Get())
        top = (normal[:, 2] > .95) & (xyz[:, 2] > xyz[:, 2].max() - .001)
        to_uv = np.linalg.lstsq(np.c_[xyz[top, :2], np.ones(top.sum())], uv[top], rcond=None)[0]
        rng, big = np.random.default_rng(149), 2 * ATLAS
        cuts, stains = Image.new('L', (big, big)), Image.new('L', (big, big))
        for i in range(620):
            at = rng.normal([0., 0.], [.048, .088])
            lean = rng.normal(0, .10) if i % 4 else rng.normal(.6, .12)          # most cuts follow the blade's present heading
            reach = rng.gamma(3., .009) * np.array([np.sin(lean), np.cos(lean)])
            ends = np.c_[np.array([at - reach, at + reach]), np.ones(2)] @ to_uv * [big, -big] + [0, big]
            strength = int(rng.integers(40, 215))
            ImageDraw.Draw(cuts).line(ends.ravel().tolist(), strength, width=int(rng.integers(2, 5)))
            if i % 5 == 0:
                ImageDraw.Draw(stains).line(ends.ravel().tolist(), strength, width=3)
        cuts, stains = (np.asarray(x.resize(shape, Image.BOX), np.float32) / 255 for x in (cuts, stains))
        fibre, wear = noise(151, shape, (26, .8)), noise(152, shape, (150, 110))
        colour = (.93 + .85 * (grain - 1) + .015 * fibre + .035 * wear)[..., None] * np.float32([.40, .232, .118])
        colour = colour * (1 - .55 * stains[..., None]) + .16 * (cuts * (1 - stains))[..., None] * np.float32([1., .82, .60])
        texel = 1 / np.abs(to_uv[[1, 0], [1, 0]]) / ATLAS
        height = 4e-6 * fibre - 5.5e-5 * cuts
        material = self.surface(
            'Board', diffuse_reflection_color_image=self.save('board_color', colour),
            geometry_normal_image=self.save('board_normal', relief(height, texel)), specular_reflection_weight=.75,
            specular_reflection_roughness_image=self.save('board_rough', .47 + .02 * fibre + .045 * wear + .25 * cuts))
        layer = self.over(mesh)
        self.bind(layer.GetPrim(), material)
        # The atlas smears its streaks over the sides. Fold the top grain down over the edges instead.
        f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        corner, st = xyz[f].astype(float), uv[f].astype(float)
        facing = unit(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]))
        limit = np.abs(xyz[:, :2]).max(0)
        rim = (np.abs(facing[:, 2]) < .8) & (np.abs(corner.mean(1)[:, :2]) > limit - .03).any(1)
        folded = corner[..., :2] - (facing[:, None, :2] * (xyz[:, 2].max() - corner[..., 2:]))
        st[rim] = np.concatenate([folded, np.ones((len(f), 3, 1))], -1)[rim] @ to_uv
        self.st(layer, st)

    def fruit(self, mesh, flesh):
        """Dark waxy peel and wet white flesh in one atlas, held to the uncut fruit through every topology change."""
        sequence = list(rest_points(mesh, flesh))
        _, first, faces, cut = sequence[0]
        centre = (first.min(0) + first.max(0)) / 2
        colours = np.asarray(mesh.GetDisplayColorPrimvar().Get(0), float)
        frame, offsets = np.eye(3), np.zeros(2)                                 # rows: across, up, normal of the cut
        _, last, last_faces, last_cut = sequence[-1]
        if last_cut.any():
            corner = last[last_faces[last_cut]]
            area = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
            normal = np.linalg.eigh(area.T @ area)[1][:, -1]
            normal *= np.sign(normal[np.abs(normal).argmax()])
            up = unit(np.array([0., 0., 1.]) - normal * normal[2])
            frame = np.stack([np.cross(up, normal), up, normal])
            facing = area @ normal > 0
            offsets = np.array([np.median((corner[facing == side] - centre).mean(1) @ normal) for side in (True, False)])
        layer = self.over(mesh)
        layer.CreateOrientationAttr(UsdGeom.Tokens.leftHanded)          # the triangles wind inward; light has to enter the flesh
        for time, rest, faces, cut in sequence:
            self.st(layer, atlas_uv(rest - centre, faces, cut, frame), time)
        self.bind(layer.GetPrim(), self._fruit_material(first - centre, sequence[0][2], colours, frame, offsets))

    def _fruit_material(self, points, faces, colours, frame, offsets):
        half = ATLAS // 2
        shape = (half, ATLAS)
        # Peel: longitude and latitude around the centre. The scan supplies the broad colour, streaks run stem to calyx.
        latitude, longitude = np.meshgrid((np.arange(512) + .5) / 512 * np.pi, (np.arange(1024) + .5) / 1024 * 2 * np.pi - np.pi,
                                          indexing='ij')
        rays = np.dstack([np.sin(latitude) * np.cos(longitude), np.sin(latitude) * np.sin(longitude), np.cos(latitude)])
        distance, near = cKDTree(unit(points)).query(rays.reshape(-1, 3), 6)
        weight = 1 / (distance + 1e-3) ** 2
        scan = (colours[near].mean(-1) * weight).sum(1) / weight.sum(1)
        low, high = np.quantile(scan, [.03, .97])
        scan = np.clip((scan - low) / (high - low), -.2, 1.3).reshape(latitude.shape).astype(np.float32)
        scan = np.asarray(Image.fromarray(scan).resize(shape[::-1], Image.BICUBIC))
        streak = noise(11, shape, (190, 14)) * .5 + noise(12, shape, (300, 40)) * .8
        mottle = noise(13, shape, (40, 46))
        tone = .20 + .022 * streak + .040 * mottle + .26 * scan + .012 * noise(19, shape, (5, 5))
        peel = ramp(tone, [0, .35, .7, 1.05, 1.4], [(.034, .0012, .004), (.082, .0022, .008), (.155, .006, .012),
                                                    (.275, .030, .026), (.42, .115, .075)])
        peel_height = 9e-6 * noise(15, shape, (150, 95)) + 4e-7 * noise(17, shape, (2.4, 2.4))
        peel_rough = .44 + .035 * mottle + .02 * noise(18, shape, (4, 4))
        peel_normal, ones = relief(peel_height, (.054e-3, .043e-3)), np.ones(shape, np.float32)
        peel = dict(color=peel, normal=peel_normal, film=peel_normal, rough=peel_rough, juice=0 * ones, wet=.38 * ones,
                    gloss=.27 + .03 * mottle)

        tiles = [self._section(points, faces, frame, offset, seed) for seed, offset in enumerate(offsets)]
        maps = {k: self.save(f'fruit_{k}', np.vstack([peel[k], np.concatenate([t[k] for t in tiles], 1)])) for k in peel}
        return self.surface(
            'Fruit', diffuse_reflection_color_image=maps['color'], geometry_normal_image=maps['normal'], diffuse_reflection_roughness=.2,
            specular_reflection_weight=.6, specular_reflection_ior=1.38, specular_reflection_roughness_image=maps['rough'],
            # Juice between the cells: part of the light enters the flesh and scatters just below the surface.
            enable_specular_transmission=True, specular_transmission_weight_image=maps['juice'],
            specular_transmission_scattering_depth=.0018, specular_transmission_color=(.99, .985, .96),
            specular_transmission_scattering_color=(.998, .995, .985),
            coat_weight_image=maps['wet'], coat_roughness_image=maps['gloss'], coat_ior=1.45, coat_normal_image=maps['film'])

    def _section(self, points, faces, frame, offset, seed):
        """Maps of one cut face, drawn inside the smooth outline of the whole fruit: damp cells under a broken film of juice."""
        half = ATLAS // 2
        shape, texel = (half, half), WINDOW / half
        loops = trimesh.Trimesh(points, faces, process=False).section(plane_origin=frame[2] * offset, plane_normal=frame[2])
        fill = np.zeros(shape, bool)
        for loop in loops.discrete if loops is not None else []:
            pixel = (loop @ frame[:2].T / WINDOW * [1, -1] + .5) * half
            tile = Image.new('1', shape)
            ImageDraw.Draw(tile).polygon(pixel.ravel().tolist(), 1)
            fill ^= np.asarray(tile)
        fill = gaussian_filter(fill.astype(np.float32), .0006 / texel) > .5
        depth = (distance_transform_edt(fill) - distance_transform_edt(~fill)).astype(np.float32) * texel * 1e3     # mm
        uneven = noise(31 + seed, shape, (28, 28))
        strands = noise(33 + seed, shape, (150, 9)) + .6 * noise(41 + seed, shape, (110, 26))
        cells = .5 * noise(35 + seed, shape, (3.2, 3.2)) + .9 * noise(43 + seed, shape, (9, 8))
        pool = noise(37 + seed, shape, (95, 70)) + .5 * noise(45 + seed, shape, (32, 24))
        inward = depth - .55 + .22 * uneven * smoothstep(depth / 2)
        colour = ramp(inward, [-.2, .15, .6, 1.8, 4.6, 10.], [(.13, .005, .010), (.30, .024, .028), (.58, .20, .17),
                                                              (.67, .47, .39), (.67, .605, .50), (.60, .60, .515)])
        body = smoothstep((inward - .5) / 1.6)
        wet = smoothstep(.62 + .55 * pool)
        colour = colour * (1 + body * (.045 * strands + .055 * cells + .03 * uneven - .10 - .12 * wet))[..., None]
        height = body * (1.4e-5 * cells + 8e-6 * strands) * (1 - .5 * wet) + 1.1e-5 * uneven
        # Juice draws up into low, smooth ridges, so a window breaks into bright patches instead of one sheet or a sparkle.
        ridges = 1e-4 * noise(47 + seed, shape, (60, 26)) + 3e-4 * noise(51 + seed, shape, (120, 100))
        film = body * (wet * ridges + 1.6e-5 * cells)
        return dict(color=colour, normal=relief(height, texel), film=relief(film, texel), rough=.42 - body * (.10 * wet - .02 * cells),
                    juice=.62 * body, wet=.38 + body * (.10 + .52 * wet), gloss=.27 - body * (.13 + .10 * wet))


def atlas_uv(points, faces, cut, frame):
    """Corner coordinates: latitude and longitude on the peel, a flat projection on the two cut faces."""
    corner = points[faces]
    longitude = np.arctan2(corner[..., 1], corner[..., 0]) / (2 * np.pi) + .5
    longitude -= np.round(longitude - longitude[:, :1])                     # keep triangles whole across the seam
    polar = np.arccos(np.clip(unit(corner)[..., 2], -1, 1)) / np.pi
    uv = np.stack([longitude, 1 - .5 * polar], -1)
    if cut.any():
        # Rim triangles in the plane of a cut belong to it too; the atlas then draws the border instead of the mesh.
        slope = unit(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])) @ frame[2]
        level = corner @ frame[2]
        cut = cut.copy()
        for side in (slope > 0, slope < 0):
            if (cut & side).any():
                plane = np.median(level[cut & side])
                cut |= side & (np.abs(slope) > .8) & (np.abs(level - plane) < .0006).all(1)
        flat, away = corner[cut], slope[cut] < 0
        uv[cut] = (flat @ frame[:2].T / WINDOW + .5) / 2 + np.where(away, .5, 0.)[:, None, None] * [1, 0]
    return uv


def rest_points(mesh, flesh):
    """Yield (time, points in the pose of the first sample, triangles, cut triangles) whenever the topology changes."""
    first = home = tree = None
    turn, shift = np.eye(3), np.zeros(3)

    def fit(a, b):
        ca, cb = a.mean(0), b.mean(0)
        u, _, w = np.linalg.svd((a - ca).T @ (b - cb))
        r = w.T @ np.diag([1, 1, np.sign(np.linalg.det(w.T @ u.T))]) @ u.T
        return r, cb - r @ ca

    before = None
    for time in mesh.GetPointsAttr().GetTimeSamples():
        now = np.asarray(mesh.GetPointsAttr().Get(time), float)
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(time)).reshape(-1, 3)
        if before is not None and np.array_equal(faces, before):
            turn, shift = fit(home, now)
            continue
        colour = np.asarray(mesh.GetDisplayColorPrimvar().Get(time))
        inside = np.isclose(colour, flesh, atol=1e-5).all(1)
        if first is None:
            first, tree, home = now, cKDTree(now), now
        else:                                                               # new triangles: align the old peel
            for _ in range(20):
                distance, near = tree.query((now[~inside] - shift) @ turn)
                close = distance <= np.quantile(distance, .7)
                turn, shift = fit(first[near[close]], now[~inside][close])
            home = (now - shift) @ turn
        before = faces
        yield time, home, faces, inside[faces].sum(1) >= 2
