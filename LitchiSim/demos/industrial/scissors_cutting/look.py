"""Render-only paper workshop around a recorded cut.

Everything is written to a layer that composes above the recorded stage: materials, normals and texture
coordinates of the recorded parts, room, props, lights and the film camera. Recorded points, topology and poses
are read, never written.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from litchisim.render.ovrtx.film import area_light, film_camera, new_stage, omni_surface, vec3, write_mesh
from litchisim.render.ovrtx.solids import (Part, box_uv, crease_normals, grid_faces, lathe, merge, rounded_box,
                                           tube, unit)
from litchisim.render.ovrtx.task_sets import set_camera

from .textures import BLADE_TILE, BLADE_ZONES, HANDLE_TILE, SHEET_TILE, Maps

DATA = Path(__file__).resolve().parents[3] / 'data/runtime'
ROOMS = DATA / 'sets/home_rooms/textures'
BENCH_TOP = 0.325
# Film shots: first frame, eye, target, lens (mm), f-number.
SHOTS = ((0, (0.90, -0.84, 0.80), (0.212, 0.03, 0.486), 60.0, 7.1),
         (25, (0.2561, 0.2163, 0.7467), (0.3138, 0.001, 0.546), 112.0, 32.0),
         (85, (0.4825, 0.1748, 0.7148), (0.3097, -0.0041, 0.547), 165.0, 29.0))
FOCUS = (0.300, -0.0015, 0.546)


def turned(degrees, axis=2):
    a, b = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    r[a, a], r[a, b], r[b, a], r[b, b] = c, -s, s, c
    return r


def printed(size, radius):
    """A thin sheet whose top shows one whole map from corner to corner."""
    part = rounded_box(size, radius=radius)
    return part._replace(uv=part.v[:, :2] + np.array(size[:2]) / 2)


class Set:
    """Places parts under one scope and names them in order."""

    def __init__(self, stage, maps):
        self.stage, self.count = stage, 0
        self.looks = looks = {}

        def look(name, **inputs):
            looks[name] = omni_surface(stage, f'/World/Look/Materials/{name}', diffuse_reflection_weight=1.0, **inputs)

        def textured(name, kind, **inputs):
            look(name, diffuse_reflection_color_image=getattr(maps, kind + '_color'),
                 specular_reflection_roughness_image=getattr(maps, kind + '_rough'),
                 geometry_normal_image=getattr(maps, kind + '_normal'), **inputs)

        def plastic(name, colour, kind='shell', **inputs):
            look(name, diffuse_reflection_color=colour, specular_reflection_roughness_image=getattr(maps, kind + '_rough'),
                 geometry_normal_image=getattr(maps, kind + '_normal'), **inputs)

        textured('sheet', 'sheet', specular_reflection_weight=0.35, diffuse_reflection_roughness=0.6)
        textured('blade', 'blade', metalness_image=maps.blade_metal)
        textured('handle', 'handle', metalness_image=maps.handle_metal, coat_weight=0.2, coat_roughness=0.22,
                 thin_walled=True)
        textured('fixture', 'fixture', metalness=0.85)
        textured('mat', 'mat', specular_reflection_weight=0.7)
        for kind in ('oak', 'walnut', 'floor'):
            textured(kind, kind, specular_reflection_weight=0.8)
        textured('wall', 'wall', specular_reflection_weight=0.3)
        look('ream', diffuse_reflection_color_image=maps.ream_color, geometry_normal_image=maps.ream_normal,
             specular_reflection_weight=0.2, specular_reflection_roughness=0.7)
        look('label', diffuse_reflection_color_image=maps.label_color, specular_reflection_weight=0.25,
             specular_reflection_roughness=0.7)
        look('layout', diffuse_reflection_color_image=maps.layout_color, specular_reflection_weight=0.3,
             specular_reflection_roughness=0.72, diffuse_reflection_roughness=0.5)
        look('slip', diffuse_reflection_color=(0.085, 0.145, 0.205), specular_reflection_weight=0.3,
             specular_reflection_roughness=0.7, thin_walled=True)
        look('tape', diffuse_reflection_color=(0.62, 0.50, 0.30), specular_reflection_weight=0.6,
             specular_reflection_roughness=0.45, geometry_normal_image=maps.ream_normal)
        look('ruler', diffuse_reflection_color_image=maps.ruler_color, metalness_image=maps.ruler_metal,
             specular_reflection_roughness_image=maps.ruler_rough)
        plastic('arm_white', (0.62, 0.61, 0.58), coat_weight=0.25, coat_roughness=0.15)
        plastic('arm_dark', (0.022, 0.023, 0.025))
        plastic('arm_grey', (0.36, 0.36, 0.355))
        plastic('hand_shell', (0.335, 0.327, 0.303))
        plastic('hand_joint', (0.50, 0.50, 0.49), metalness=0.9)
        plastic('fingertip', (0.030, 0.032, 0.034), 'rubber', specular_reflection_weight=0.7)
        plastic('enamel', (0.225, 0.275, 0.235), coat_weight=0.3, coat_roughness=0.2)
        plastic('black', (0.02, 0.02, 0.021))
        plastic('steel', (0.66, 0.65, 0.63), metalness=1.0)
        plastic('brass', (0.72, 0.52, 0.26), metalness=1.0)
        for name, colour in dict(blue=(0.085, 0.145, 0.205), rust=(0.33, 0.105, 0.055), moss=(0.135, 0.165, 0.090)).items():
            plastic('cloth_' + name, colour, 'cloth', specular_reflection_weight=0.5, diffuse_reflection_roughness=0.6)
        for name, colour in dict(white=(0.74, 0.73, 0.70), cream=(0.68, 0.61, 0.47), blue=(0.12, 0.20, 0.29),
                                 rust=(0.40, 0.13, 0.06), moss=(0.18, 0.23, 0.12), kraft=(0.40, 0.27, 0.155)).items():
            look('paper_' + name, diffuse_reflection_color=colour, diffuse_reflection_roughness=0.5,
                 geometry_normal_image=maps.sheet_normal, specular_reflection_weight=0.3,
                 specular_reflection_roughness=0.75)

    def add(self, part, look, tile=0.1, swap=False):
        self.count += 1
        uv = part.uv[:, ::-1] if swap else part.uv
        return write_mesh(self.stage, f'/World/Look/Set/part_{self.count:03d}', part.v, part.f, part.n, uv,
                          self.looks[look], tile=tile)

    def wood(self, size, centre, look='oak', radius=0.002, tile=0.55):
        """A board whose grain, vertical in the wood maps, follows its longest side."""
        shift = np.array([0.173, 0.291]) * self.count
        part = rounded_box(size, centre, radius)
        # rounded_box turns each face's own long side along u; end faces keep that and read as cross-cut ends.
        return self.add(part._replace(uv=part.uv + shift), look, tile, swap=True)

    def stack(self, centre, size, colour, sheets, seed, angle=0.0):
        """A ream: cut edges below and loose slightly turned sheets on top, or a pad under a labelled cloth cover."""
        rng = np.random.default_rng(seed)
        x, y, z = centre
        r = turned(angle)
        self.add(rounded_box((*size[:2], size[2]), radius=0.0004).moved((x, y, z + size[2] / 2), r), 'ream', (0.12, 0.05))
        if colour in ('blue', 'rust', 'moss'):
            for height in (0.0, size[2]):
                self.add(rounded_box((size[0] + 0.004, size[1] + 0.004, 0.0018), radius=0.0007).moved(
                    (x, y, z + height + 0.0009), r), 'cloth_' + colour, 0.04)
            label = np.array([size[0] * 0.18, 0.0, 0.0])
            self.add(printed((0.052, 0.034, 0.0003), 0.0001).moved(
                np.array([x, y, z + size[2] + 0.0019]) + r @ label, r @ turned(90.0)), 'label', (0.052, 0.034))
            return
        look = 'layout' if colour == 'white' else 'paper_' + colour
        for i in range(sheets):
            top = z + size[2] + 0.0004 * (i + 0.5)
            sheet = printed if look == 'layout' else rounded_box
            self.add(sheet((*size[:2], 0.0003), radius=0.0001).moved(
                (x + rng.normal(0, 0.0012), y + rng.normal(0, 0.0012), top), turned(angle + rng.normal(0, 0.7))),
                look, size[:2] if look == 'layout' else SHEET_TILE)

    def slip(self, start, heading, length, width, bend, lift, look):
        """A narrow trimming lying on the mat: ``bend`` turns it in plane, ``lift`` raises its far end."""
        t = np.linspace(0, 1, 25)
        a = np.radians(heading + bend * t)
        step = np.c_[np.cos(a), np.sin(a)] * length / 24
        line = np.c_[np.cumsum(step, 0) + start, BENCH_TOP + 0.0004 + lift * t ** 3]
        across = np.c_[-np.sin(a), np.cos(a), 0.25 * np.sin(5 * t)] * width / 2
        v = np.stack([line - across, line + across], 1).reshape(-1, 3)
        f = grid_faces(25, 2)
        n = crease_normals(v, f, 180.0)
        if n[..., 2].mean() < 0:
            f, n = f[:, ::-1], -n[:, ::-1]
        self.add(Part(v, f, n, np.c_[np.repeat(t * length, 2), np.tile([0, width], 25)]), look, SHEET_TILE)


def override(stage, path, normals, uv, tile, material, frame=None):
    """Shade a recorded mesh with corner normals and coordinates; its geometry stays in the source."""
    mesh = UsdGeom.Mesh(stage.OverridePrim(path))
    at = Usd.TimeCode.Default() if frame is None else Usd.TimeCode(frame)
    mesh.CreateNormalsAttr().Set(vec3(normals.reshape(-1, 3)), at)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                                           UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2) / tile, np.float32)), at)
    if not frame:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def surface_kind(name, colour):
    if 'elastomer' in name:
        return 'fingertip'
    if name.startswith('geometry_'):
        return 'hand_joint'
    if name.startswith('right_'):
        return 'hand_shell'
    if name.startswith('fr3_'):
        if max(colour) - min(colour) > 0.3:
            return None                                 # status lights and marks keep their recorded colour
        return 'arm_white' if min(colour) > 0.85 else 'arm_grey' if min(colour) > 0.3 else 'arm_dark'
    if name.endswith('_blade') or name.endswith('_handle'):
        return name.rsplit('_', 1)[1]
    return {'bench': 'oak', 'floor': 'floor'}.get(name, 'oak' if name.startswith('bench_leg') else 'fixture')


def dress_parts(stage, source, looks):
    tiles = dict(blade=BLADE_TILE, handle=HANDLE_TILE, oak=0.55, floor=1.0, fixture=0.12)
    for prim in source.GetPrimAtPath('/World').GetChildren():
        mesh, name = UsdGeom.Mesh(prim.GetChild('Geometry')), prim.GetName()
        if not mesh or name == 'card':
            continue
        colour = prim.GetPrimAtPath('Looks/Material/Surface').GetAttribute('inputs:diffuseColor').Get()
        kind = surface_kind(name, colour)
        if kind is None:
            continue
        v = np.asarray(mesh.GetPointsAttr().Get(), float)
        f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        n = crease_normals(v, f, 180.0 if kind == 'handle' else 28.0)
        flat = np.repeat(unit(n.sum(1)), 3, 0)
        uv = box_uv(v[f].reshape(-1, 3), flat)
        if kind == 'handle':
            n = relax(v, f, n)
            uv[np.abs(flat).argmax(1) != 0, 0] += HANDLE_TILE / 2       # keep the rivet on the broad faces
        if name == 'bench':                                             # the maps' grain is vertical
            uv = np.where(np.abs(flat[:, 2:]) < 0.5, uv[:, ::-1], uv)
        if kind == 'blade':
            uv = blade_uv(v, f, flat, 1 if name == 'scissors_bottom_blade' else -1)
        override(stage, mesh.GetPath(), n, uv, tiles.get(kind, 0.1), looks[kind])


def blade_uv(v, f, flat, side):
    """Distance from the cutting edge and length along the blade, so the honed edge can be drawn as a straight band.

    ``side`` is +1 for the blade whose edge lies toward +y of its mesh and whose flat inner face looks along -x, and -1
    for its mirror image. Each face kind reads its own strip of the maps.
    """
    order = np.argsort(v[:, 2])
    stations = np.split(order, np.flatnonzero(np.diff(v[order, 2]) > 0.002) + 1)
    edge = np.array([v[s[np.argmax(side * v[s, 1])], 1:] for s in stations])
    p, x = v[f].reshape(-1, 3), flat[:, 0] * side
    broad = np.abs(flat).argmax(1) == 0
    across = np.where(broad, side * (np.interp(p[:, 2], edge[:, 1], edge[:, 0]) - p[:, 1]), p[:, 0])
    return np.c_[across + np.where(broad, np.where(x > 0, BLADE_ZONES[0], BLADE_ZONES[1]), BLADE_ZONES[2]), p[:, 2]]


def relax(v, f, n, rounds=12):
    """Diffuse corner normals over the surface so millimetre scan noise stops breaking up reflections."""
    _, point = np.unique(np.round(v / 1e-6).astype(np.int64), axis=0, return_inverse=True)
    g = point.ravel()[f]
    normal = np.zeros((g.max() + 1, 3))
    np.add.at(normal, g.ravel(), n.reshape(-1, 3))
    normal = unit(normal)
    for _ in range(rounds):
        total = 0.5 * normal
        for i in range(3):
            np.add.at(total, g[:, i], normal[g[:, (i + 1) % 3]] * 0.5)
            np.add.at(total, g[:, i], normal[g[:, (i + 2) % 3]] * 0.5)
        normal = unit(total)
    return normal[g]


def dress_sheet(stage, source, states, frames, look):
    """Fix the card texture to the recorded material coordinates; cut rims read a separate band of the maps."""
    path = '/World/card/Geometry'
    mesh = UsdGeom.Mesh(source.GetPrimAtPath(path))
    with h5py.File(states) as record:
        for frame in range(frames):
            v = np.asarray(mesh.GetPointsAttr().Get(frame), float)
            f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(frame)).reshape(-1, 3)
            rest = record[str(frame)]['material_uv'][:]
            count = len(rest)
            if len(v) != 2 * count:
                raise ValueError(f'sheet state {frame} does not match the recorded stage')
            upper = f < count
            rim = upper.any(1) & ~upper.all(1)
            uv = np.tile(rest, (2, 1))[f] + SHEET_TILE / 2
            uv[rim] = np.dstack([np.where(upper[rim], 0.090, 0.110) * SHEET_TILE, rest[f[rim] % count].sum(2)])
            override(stage, path, crease_normals(v, f, 40.0, 1e-7), uv, SHEET_TILE, look, frame)


def furnish(s):
    """The low work table, its tools and the storage wall. Nothing comes within 20 mm of a recorded moving part."""
    top = BENCH_TOP
    # Lipping rounds the table edge; the mat is let into the top, level with the surface the chips rest on.
    for x, y, size in ((0.106, 0, (0.008, 0.716, 0.050)), (0.614, 0, (0.008, 0.716, 0.050)),
                       (0.36, -0.354, (0.500, 0.008, 0.050)), (0.36, 0.354, (0.500, 0.008, 0.050))):
        s.wood(size, (x, y, 0.300), 'walnut', 0.0018)
    x, y = np.meshgrid([0.140, 0.590], [-0.300, 0.300])
    s.add(Part(np.c_[x.ravel(), y.ravel(), np.full(4, top + 0.00005)], grid_faces(2, 2), np.tile([0, 0, 1.0], (4, 1)),
               np.c_[(x.ravel() - 0.14), (y.ravel() + 0.30)]), 'mat', (0.45, 0.60))
    # The post gets a bolted foot and the jaws a low screw that stays out of the film's view of the paper.
    s.add(rounded_box((0.070, 0.070, 0.008), (0.287, 0.042, top + 0.004), 0.0012), 'fixture', 0.12)
    for dx in (-0.025, 0.025):
        for dy in (-0.025, 0.025):
            bolt = lathe([(0, 0.0048), (0.0026, 0.0048), (0.0034, 0.0040), (0.0034, 0), (0.0055, 0), (0.0055, -0.001)][::-1], 24)
            s.add(bolt.moved((0.287 + dx, 0.042 + dy, top + 0.009)), 'steel')
    s.add(lathe([(0.0034, 0), (0.0034, 0.0016), (0.0030, 0.0020), (0.0016, 0.0020), (0.0015, 0.0018), (0.0015, 0.0008),
                 (0, 0.0008)], 48).moved((0.287, 0.037, 0.5505)), 'steel', 0.1)
    # Paper and tools on the table.
    s.stack((0.265, 0.235, top), (0.210, 0.148, 0.016), 'white', 4, 1, 3.0)
    s.stack((0.265, 0.235, top + 0.0178), (0.148, 0.105, 0.007), 'blue', 3, 2, -4.0)
    s.stack((0.235, -0.235, top), (0.210, 0.148, 0.004), 'white', 5, 3, -8.0)
    s.add(printed((0.300, 0.030, 0.001), 0.0002).moved(
        (0.548, -0.055, top + 0.0008), turned(87.0)), 'ruler', (0.300, 0.030))
    jar = [(0, 0), (0.034, 0), (0.036, 0.002), (0.036, 0.092), (0.0345, 0.094), (0.033, 0.092), (0.033, 0.006), (0, 0.006)]
    s.add(lathe(jar, 72).moved((0.505, 0.235, top)), 'enamel', 0.1)
    rng = np.random.default_rng(7)
    for i, look in enumerate(('paper_kraft', 'paper_rust', 'black', 'paper_blue', 'oak', 'enamel', 'paper_moss')):
        a, r = 0.9 * i, 0.024
        foot, lean = np.array([-r * np.cos(a), -r * np.sin(a), 0.008]), np.array([r * np.cos(a), r * np.sin(a), 0.094])
        way = unit(lean - foot)
        end = foot + way * rng.uniform(0.150, 0.185)
        pencil = tube([foot, end], 0.0036, 6)
        cone = tube([end, end + way * 0.012], [0.0036, 0.0011], 12)
        lead = tube([end + way * 0.012, end + way * 0.016], [0.0011, 0.0003], 12)
        s.add(pencil.moved((0.505, 0.235, top)), look, 0.05)
        s.add(cone.moved((0.505, 0.235, top)), 'oak', 0.55)
        s.add(lead.moved((0.505, 0.235, top)), 'black', 0.05)
    # Craft knife and bone folder, resting on the mat clear of the clamp.
    knife = merge([rounded_box((0.128, 0.017, 0.010), radius=0.004), rounded_box((0.020, 0.012, 0.0125), (0.012, 0, 0), 0.002)])
    s.add(knife.moved((0.440, 0.120, top + 0.0064), turned(63.0)), 'black')
    s.add(rounded_box((0.026, 0.009, 0.0006), radius=0.0002).moved((0.440, 0.120, top + 0.0064) + turned(63.0) @ [0.074, 0, 0],
                                                                turned(63.0)), 'steel')
    s.add(rounded_box((0.150, 0.021, 0.0035), radius=0.0016).moved((0.418, -0.245, top + 0.0018), turned(24.0)), 'paper_cream')
    # Paper tape, and trimmings of the blue cover paper left by earlier work.
    s.add(lathe([(0.0380, 0), (0.0440, 0), (0.0444, 0.0006), (0.0444, 0.0186), (0.0440, 0.0192), (0.0380, 0.0192),
                 (0.0380, 0)], 96).moved((0.422, 0.270, top)), 'tape', (0.05, 0.05))
    s.add(lathe([(0.0379, 0.0194), (0.0362, 0.0194), (0.0362, 0), (0.0379, 0)], 96).moved((0.422, 0.270, top)), 'paper_kraft', 0.08)
    for start, heading, length, width, bend, lift in (((0.335, 0.100), 10, 0.070, 0.0032, 26, 0.004), ((0.345, 0.088), -8, 0.050, 0.0024, -22, 0.006),
                                                      ((0.368, 0.045), -20, 0.038, 0.0040, 16, 0.002), ((0.168, 0.072), 62, 0.058, 0.0030, 30, 0.005)):
        s.slip(start, heading, length, width, bend, lift, 'slip')
    desk_lamp(s)
    room(s)


LAMP_HEAD, LAMP_AIM = np.array([0.485, 0.245, 0.735]), np.array([0.290, 0.010, 0.545])


def desk_lamp(s):
    base = np.array([0.560, 0.312, BENCH_TOP])
    s.add(lathe([(0.044, 0), (0.0445, 0.002), (0.0445, 0.012), (0.042, 0.015), (0.008, 0.017), (0.008, 0.030), (0, 0.030)],
                72).moved(base), 'enamel')
    elbow = base + [0.050, 0.020, 0.300]
    neck = LAMP_HEAD + [0.012, 0.018, 0.050]
    for a, b in ((base + [0, 0, 0.026], elbow), (elbow, neck)):
        side = unit(np.cross(b - a, [0, 0, 1.0])) * 0.006
        for sign in (-1, 1):
            s.add(tube([a + sign * side, b + sign * side], 0.0026, 14), 'steel')
        s.add(tube([b - 2.2 * side, b + 2.2 * side], 0.0075, 24), 'black')
    down = unit(LAMP_AIM - LAMP_HEAD)
    x = unit(np.cross([0, 1.0, 0], -down))
    frame = np.column_stack([x, np.cross(-down, x), -down])
    shade = [(0.050, -0.020), (0.0505, -0.0195), (0.044, 0.008), (0.026, 0.036), (0.016, 0.044), (0.016, 0.060), (0.012, 0.064),
             (0, 0.064)]
    s.add(lathe(shade, 80).moved(LAMP_HEAD, frame), 'enamel')
    s.add(lathe([(r - 0.0012 if r > 0.002 else 0, z - 0.0008) for r, z in shade[1:5]][::-1] , 80).moved(LAMP_HEAD, frame),
          'paper_white')


def room(s):
    """Boards, plaster walls, a plan chest and a shelf; every piece stands on the floor or is fixed to the wall."""
    def sheet(size, centre, rotation, look, tile):
        x, y = np.meshgrid([-size[0] / 2, size[0] / 2], [-size[1] / 2, size[1] / 2])
        s.add(Part(np.c_[x.ravel(), y.ravel(), np.zeros(4)], grid_faces(2, 2), np.tile([0, 0, 1.0], (4, 1)),
                   np.c_[x.ravel(), y.ravel()]).moved(centre, rotation), look, tile)
    back, left = 1.20, -1.45
    sheet((3.6, 3.4), (0.35, -0.5, -0.0003), np.eye(3), 'floor', 1.0)
    sheet((3.6, 2.4), (0.35, back, 1.2), turned(90.0, 0), 'wall', 1.3)
    sheet((3.4, 2.4), (left, -0.5, 1.2), turned(90.0) @ turned(90.0, 0), 'wall', 1.3)
    s.wood((3.6, 0.014, 0.085), (0.35, back - 0.007, 0.0425), 'walnut')
    s.wood((0.014, 3.4, 0.085), (left + 0.007, -0.5, 0.0425), 'walnut')
    # Plan chest: carcass, recessed plinth, five drawers with 3 mm gaps, label frames and pulls.
    x0, x1, y0, y1 = -1.30, -0.10, 0.74, back - 0.015
    mid, width, depth = (x0 + x1) / 2, x1 - x0, y1 - y0
    s.wood((width - 0.06, depth - 0.04, 0.05), (mid, (y0 + y1) / 2 + 0.01, 0.025), 'black')
    s.wood((width, depth, 0.012), (mid, (y0 + y1) / 2, 0.056), 'oak')
    s.wood((width + 0.024, depth + 0.012, 0.022), (mid, (y0 + y1) / 2 - 0.006, 0.441), 'oak', 0.003)
    for x in (x0 + 0.009, x1 - 0.009):
        s.wood((0.018, depth, 0.368), (x, (y0 + y1) / 2, 0.246), 'oak')
    s.wood((width - 0.036, depth - 0.03, 0.366), (mid, (y0 + y1) / 2 + 0.014, 0.246), 'black')
    for i in range(5):
        z = 0.0995 + 0.0732 * i
        s.wood((width - 0.042, 0.018, 0.0702), (mid, y0 + 0.009, z), 'oak', 0.0012)
        for x in (mid - 0.30, mid + 0.30):
            s.add(rounded_box((0.070, 0.003, 0.026), (x, y0 - 0.0015, z + 0.008), 0.0008), 'brass')
            s.add(rounded_box((0.058, 0.001, 0.016), (x, y0 - 0.0034, z + 0.009), 0.0003), 'paper_cream', SHEET_TILE)
            s.add(tube([(x - 0.022, y0, z - 0.012), (x - 0.020, y0 - 0.012, z - 0.014), (x + 0.020, y0 - 0.012, z - 0.014),
                        (x + 0.022, y0, z - 0.012)], 0.0026, 12), 'brass')
    top = 0.452
    for i, (x, y, w, d, h, colour, a) in enumerate((
            (-1.04, 0.95, 0.42, 0.297, 0.052, 'cream', 1.5), (-0.60, 0.97, 0.297, 0.21, 0.075, 'white', -3.0),
            (-0.60, 0.97, 0.297, 0.21, 0.030, 'rust', 2.0), (-0.255, 0.98, 0.210, 0.297, 0.046, 'moss', 4.0))):
        s.stack((x, y, top + (0.077 if i == 2 else 0)), (w, d, h), colour, 3, 10 + i, a)
    shelf = 0.835
    for x in (-1.18, -0.62, -0.06):
        s.wood((0.022, 0.20, 0.022), (x, back - 0.10, shelf - 0.022), 'walnut')
        s.wood((0.022, 0.022, 0.15), (x, back - 0.011, shelf - 0.108), 'walnut')
    s.wood((1.30, 0.235, 0.022), (-0.62, back - 0.1175, shelf), 'oak', 0.003)
    rng = np.random.default_rng(3)
    up = shelf + 0.011
    x = -1.22
    for i, colour in enumerate(('kraft', 'white', 'blue', 'kraft', 'cream', 'rust')):
        w = (0.17, 0.225, 0.20, 0.15, 0.225, 0.16)[i]
        if colour == 'kraft':
            h = 0.125 + 0.02 * i
            s.add(rounded_box((w, 0.17, h), (x + w / 2, back - 0.115, up + h / 2), 0.002), 'paper_kraft', SHEET_TILE)
            s.add(rounded_box((w + 0.006, 0.176, 0.032), (x + w / 2, back - 0.115, up + h - 0.012), 0.002), 'paper_kraft', SHEET_TILE)
            s.add(rounded_box((0.075, 0.001, 0.035), (x + w / 2, back - 0.2013, up + 0.055), 0.0003), 'paper_cream', SHEET_TILE)
        else:
            s.stack((x + w / 2, back - 0.115, up), (w - 0.02, 0.16, 0.045 + 0.02 * (i % 3)), colour, 4, 30 + i, rng.normal(0, 2))
        x += w + 0.022
    # Rolls stand in a crock beside the chest.
    crock = [(0, 0), (0.080, 0), (0.092, 0.02), (0.098, 0.14), (0.094, 0.24), (0.098, 0.25), (0.092, 0.25), (0.086, 0.14),
             (0.075, 0.02), (0, 0.02)]
    s.add(lathe(crock, 96).moved((0.075, 1.05, 0)), 'enamel')
    for i, (dx, dy, lean, colour) in enumerate(((-0.03, 0.02, -0.03, 'kraft'), (0.035, 0.03, 0.05, 'white'), (0.0, -0.035, 0.01, 'cream'),
                                                (0.04, -0.02, 0.07, 'blue'))):
        a, b = np.array([0.075 + dx, 1.05 + dy, 0.022]), np.array([0.075 + dx + lean, 1.05 + dy + 0.02, 0.56 + 0.06 * i])
        s.add(tube([a, b], 0.019 + 0.003 * (i % 2), 40), 'paper_' + colour, SHEET_TILE)
    # Window: frame, sill and glazing bars in front of the light that stands for the sky.
    wx, wz, w, h = WINDOW
    for dx in (-w / 2 - 0.025, w / 2 + 0.025):
        s.wood((0.05, 0.05, h + 0.10), (wx + dx, back - 0.025, wz), 'walnut', 0.003)
    for dz in (-h / 2 - 0.025, h / 2 + 0.025):
        s.wood((w, 0.05, 0.05), (wx, back - 0.025, wz + dz), 'walnut', 0.003)
    s.wood((w + 0.16, 0.11, 0.022), (wx, back - 0.055, wz - h / 2 - 0.061), 'walnut', 0.004)
    s.wood((0.022, 0.028, h), (wx, back - 0.030, wz), 'walnut', 0.002)
    for dz in (-h / 6, h / 6):
        s.wood((w, 0.028, 0.022), (wx, back - 0.030, wz + dz), 'walnut', 0.002)


WINDOW = (0.80, 1.02, 0.80, 1.05)       # centre x, centre z, width, height


def light(stage, environment):
    """Sky through the window, a warm task lamp and a dim workshop panorama for reflections."""
    x, z, w, h = WINDOW
    centre = np.array([x, 1.192, z])
    area_light(stage, '/World/Look/Lights/window', (w, h), centre, centre + [-0.25, -1.0, -0.22], 9500.0, (1.0, 0.99, 0.965),
               visible=True)
    # The opposite window, behind the camera, keeps the storage side readable at about a quarter of the key.
    area_light(stage, '/World/Look/Lights/far_window', (1.4, 1.1), (-0.60, -2.15, 1.40), (0.10, 0.20, 0.45), 4200.0,
               (1.0, 0.985, 0.95))
    aim = unit(LAMP_AIM - LAMP_HEAD)
    area_light(stage, '/World/Look/Lights/lamp', 0.020, LAMP_HEAD - 0.004 * aim, LAMP_AIM, 34000.0, (1.0, 0.80, 0.58))
    dome = UsdLux.DomeLight.Define(stage, '/World/Look/Lights/room')
    dome.CreateIntensityAttr(520.0)
    dome.CreateTextureFileAttr(environment.as_posix())
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    UsdGeom.Xformable(dome).AddRotateXYZOp().Set((0.0, 0.0, 200.0))


def build_look(folder, episode, states, frames, fps):
    """Write ``look.usdc`` and its maps into a new ``folder``; return the layer path."""
    folder = Path(folder).resolve()
    folder.mkdir(parents=True)
    maps = Maps(folder / 'maps')
    for name, kind, gain, contrast in (('oak', 'oak_veneer_01', (0.86, 0.90, 0.95), 0.9), ('walnut', 'walnut_veneer', (0.62, 0.58, 0.55), 1.0),
                                       ('floor', 'wood_floor', (0.95, 0.93, 0.90), 0.85), ('wall', 'painted_plaster_wall', (1.16, 1.13, 1.05), 0.7)):
        maps.copy(name + '_color', ROOMS / kind / f'{kind}_diff_2k.jpg', gain, contrast)
        maps.copy(name + '_rough', ROOMS / kind / f'{kind}_rough_2k.jpg')
        maps.copy(name + '_normal', ROOMS / kind / f'{kind}_nor_gl_2k.jpg')
    # Bluish daylight in the panorama's doorway turns white shells violet, so most of its colour is evened out.
    panorama = cv2.imread(str(DATA / 'measure_board/shop.hdr'), cv2.IMREAD_UNCHANGED)
    cast = panorama.mean((0, 1)) / panorama.mean()
    grey = panorama.mean(2, keepdims=True) * (1 + cast) / 2
    cv2.imwrite(str(folder / 'maps/workshop.hdr'), np.float32(0.35 * panorama + 0.65 * grey))
    source = Usd.Stage.Open(str(episode))
    path = folder / 'look.usdc'
    stage = new_stage(path, frames=frames, fps=fps)
    dressing = Set(stage, maps)
    dress_parts(stage, source, dressing.looks)
    dress_sheet(stage, source, states, frames, dressing.looks['sheet'])
    furnish(dressing)
    light(stage, Path('maps/workshop.hdr'))
    stage.GetRootLayer().Save()
    return path


def view_layer(folder, look, view, frames, fps):
    """The look plus one camera: the recorded closeup, the original three-shot overview or the film."""
    path = Path(folder).resolve() / f'{view}.usda'
    stage = new_stage(path, frames=frames, fps=fps)
    stage.GetRootLayer().subLayerPaths = [f'./{Path(look).name}']
    if view == 'overview':
        set_camera(stage, 'snip', frames, 4 / 3, fps)
    elif view == 'film':
        index = np.searchsorted([shot[0] for shot in SHOTS], np.arange(frames), side='right') - 1
        eyes, targets, lens, stop = (np.array([shot[k] for shot in SHOTS], float)[index] for k in (1, 2, 3, 4))
        film_camera(stage, '/World/camera_overview', eyes, targets, FOCUS, lens, stop)
    stage.GetRootLayer().Save()
    return path
