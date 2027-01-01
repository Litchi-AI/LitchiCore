"""A stainless prep station and a scored end-grain chopping block."""

import numpy as np
import trimesh as tm
from pxr import UsdShade
from scipy.spatial.transform import Rotation

from demos.food.lime_slicing.citrus import surface
from litchisim.render.ovrtx.workshop import BLACK, DARK, ROOT, STEEL, TEAL, WHITE

from .model import (
    BASE,
    BED,
    BOARD,
    BOWL,
    FLOOR,
    GRIP,
    HEIGHT,
    RIM,
    SPAN,
    TWIST,
    WALL,
    WIDTH,
    wedge,
)


def revolve(s, p, profile, color=STEEL, finish="metal"):
    obj = tm.creation.revolve(np.array(profile), sections=116)
    s.mesh(obj.vertices + p, obj.faces, color, finish, smooth=True)


def basin(s, p, r, h, bed):
    profile = np.array(
        [
            (0, 0),
            (bed - 0.002, 0),
            (bed + 0.001, 0.001),
            (r + 0.002, h - 0.0015),
            (r + 0.003, h),
            (r + 0.002, h + 0.002),
            (r, h + 0.0027),
            (r - 0.002, h + 0.001),
            (r - 0.002, h - 0.002),
            (bed + 0.002, 0.006),
            (bed - 0.001, 0.003),
            (0, 0.003),
        ]
    )
    receiver = p[0] < 0
    bowl = tm.creation.revolve(profile, sections=116)
    # Unroll each side from its centre, so the finish keeps its scale on the wall.
    ring = np.hypot(*bowl.vertices[:, :2].T)
    arcs = [
        np.r_[0, np.cumsum(np.linalg.norm(np.diff(side, axis=0), axis=1))]
        for side in (profile[:7], profile[:5:-1])
    ]
    arc = np.r_[arcs[0], arcs[1][-2::-1]]
    near = np.linalg.norm(
        np.c_[ring, bowl.vertices[:, 2]][:, None] - profile[None], axis=2
    ).argmin(1)
    uv = 0.5 + bowl.vertices[:, :2] * (
        arc[near] / np.maximum(ring, 1e-6) / (2.02 * arc.max())
    )[:, None]
    # The receiver is enamelled steel with a dark rim; the supply bowl is bare.
    finish = "glaze" if receiver else "spun"
    look = UsdShade.Material.Get(s.s, "/World/LimeMaterials/" + finish)
    name = "/World/Receiver" if receiver else "/World/Spare"
    surface(s.s, name, bowl.vertices + p, bowl.faces, look, uv)
    seam = ((0.55, 0.53, 0.46), "") if receiver else (STEEL, "metal")
    rim = ((0.012, 0.024, 0.048), "screen") if receiver else (STEEL, "metal")
    for rad, z, w, (color, kind) in (
        (r, h, 0.0023, rim),
        (bed - 0.003, 0.003, 0.0008, seam),
        (0.0443 if receiver else bed - 0.009, 0.0031, 0.0007, seam),
    ):
        obj = tm.creation.torus(
            major_radius=rad, minor_radius=w, major_sections=112, minor_sections=12
        )
        s.mesh(obj.vertices + p + [0.0, 0.0, z], obj.faces, color, kind, smooth=True)


def scale(s):
    cx, cy = -0.31, -0.362

    def box(x, y, z, w, d, h, col, finish=""):
        s.box([cx + x, cy + y, FLOOR + z], [w, d, h], col, finish)

    for i in [-1, 1]:
        for j in [-1, 1]:
            s.disk(
                [cx + i * 0.121, cy + j * 0.091, FLOOR + 0.009],
                0.016,
                0.018,
                BLACK,
                "rubber",
            )
    box(0.0, 0.0, 0.033, 0.288, 0.242, 0.044, DARK)
    box(0.0, -0.079, 0.057, 0.282, 0.083, 0.005, (0.03, 0.056, 0.059))
    box(0.0, 0.045, 0.062, 0.281, 0.156, 0.017, STEEL, "metal")
    box(0.0, 0.045, 0.072, 0.278, 0.154, 0.001, (0.32, 0.35, 0.36), "metal")
    for i in (-1, 1):
        box(i * 0.133, 0.045, 0.076, 0.002, 0.153, 0.008, STEEL, "metal")
    for i in range(5):
        for j in range(4):
            col = TEAL if i == 4 else (WHITE if i < 3 else (0.71, 0.18, 0.055))
            x = 0.024 + 0.024 * i
            y = -0.054 - 0.017 * j
            box(x, y, 0.062, 0.021, 0.014, 0.006, col)
            box(x, y, 0.065, 0.005, 0.001, 0.0005, DARK)
    for j in range(2):
        y = -0.061 - 0.035 * j
        box(-0.061, y, 0.061, 0.132, 0.032, 0.003, (0.006, 0.010, 0.012), "screen")
        for i in range(4):
            x = -0.027 - 0.018 * i
            for d in [-1.0, 1.0]:
                box(
                    x, y + d * 0.009, 0.063, 0.009, 0.0016, 0.0008, (0.95, 0.019, 0.007)
                )
                box(x + d * 0.005, y, 0.063, 0.0016, 0.016, 0.0008, (0.9, 0.027, 0.015))
        box(-0.052, y - 0.009, 0.063, 0.002, 0.002, 0.0009, (0.96, 0.024, 0.006))


def scene(s, wood, pork, steel):
    s.parent = ROOT
    s.box([0.0, 0.0, FLOOR - 0.025], [1.8, 1.64, 0.045], DARK)
    sheet = tm.creation.box(extents=[1.802, 1.643, 0.004])
    v = sheet.vertices + [0, 0, FLOOR - 0.002]
    worktop = UsdShade.Material.Get(s.s, "/World/LimeMaterials/worktop")
    top = surface(s.s, "/World/Worktop", v, sheet.faces, worktop, 0.5 + v[:, :2] / 1.82)
    top.SetNormalsInterpolation("uniform")
    top.GetNormalsAttr().Set(sheet.face_normals.astype("f"))
    for y in [-0.82, 0.82]:
        s.box([0.0, y, FLOOR - 0.02], [1.8, 0.008, 0.049])
    for x, y, _ in BASE:
        s.disk([x, y, FLOOR / 2], 0.108, -FLOOR, DARK)
        s.disk([x, y, HEIGHT * 0.5], 0.103, HEIGHT, STEEL)
        s.disk([x, y, FLOOR + 0.01], 0.124, 0.02, BLACK)
        s.disk([x, y, -0.014], 0.1085, 0.007, TEAL)
    for x in [-0.78, 0.78]:
        for y in [-0.72, 0.72]:
            s.box([x, y, -0.5], [0.058, 0.058, 0.8], DARK)
    s.box([0.0, 0.0, -0.935], [14.0, 14.0, 0.06], (0.18, 0.199, 0.21), "")
    for y in [0.53, 0.76]:
        s.box([-0.61, y, FLOOR + 0.028], [0.52, 0.008, 0.056])
    s.box([0.0, 0.812, FLOOR + 0.105], [1.8, 0.023, 0.21])
    x, y, r = BOARD
    # Thin metal hoops are set into the wood below the work surface.
    s.disk([x, y, FLOOR + 0.003], r - 0.006, 0.006, BLACK, "rubber", n=112)
    obj = tm.creation.revolve(
        np.array(
            [
                (0, FLOOR + 0.006),
                (r - 0.004, FLOOR + 0.006),
                (r, FLOOR + 0.010),
                (r, -0.003),
                (r - 0.001, -0.001),
                (r - 0.003, 0.0),
                (0.0, 0.0),
            ]
        ),
        sections=192,
    )
    v, f = obj.vertices, obj.faces
    u = 0.5 + v[:, :2] / (2.0 * r)
    uv = u[f].copy()
    uv[:, :, 1] = 0.2 + 0.8 * uv[:, :, 1]
    mask = v[f, 2].min(1) < -0.004
    edge = v[f[mask]]
    uv[mask, :, 0] = np.arctan2(edge[:, :, 1], edge[:, :, 0]) / (2.0 * np.pi) + 0.5
    azimuth = uv[mask, :, 0]
    azimuth += (np.ptp(azimuth, axis=1) > 0.5)[:, None] & (azimuth < 0.5)
    uv[mask, :, 0] = azimuth
    uv[mask, :, 1] = 0.19 + edge[:, :, 2] * 1.72
    surface(s.s, "/World/Block", v + [x, y, 0.0], f, wood, uv)
    for z in (-0.084, -0.028):
        revolve(
            s,
            [x, y, z],
            [(r, -0.005), (r + 0.00075, -0.0048), (r + 0.00075, 0.0048), (r, 0.005)],
            (0.27, 0.25, 0.22),
        )
        for a in np.arange(12) * np.pi / 6:
            obj = tm.creation.icosphere(subdivisions=1, radius=0.002)
            s.mesh(
                obj.vertices
                + [x + (r + 0.0007) * np.cos(a), y + (r + 0.0007) * np.sin(a), z],
                obj.faces,
                STEEL,
                "metal",
            )
    basin(s, [*BOWL, FLOOR], RIM, WALL, BED)
    scale(s)
    # A second supply bowl behind the guide hand.
    basin(s, [0.280, -0.056, FLOOR], 0.098, 0.092, 0.055)
    rng = np.random.default_rng(413)
    for j in range(3):
        for i in range(10):
            alpha = i * np.pi / 4 + j * 0.77 + 0.22 * rng.normal()
            d = rng.uniform(0.046, 0.069) if i < 8 else 0.016
            c = np.array(
                [
                    d * np.cos(alpha),
                    d * np.sin(alpha),
                    0.019 + j * 0.026 + rng.uniform(-0.004, 0.004),
                ]
            )
            m = tm.creation.icosphere(subdivisions=2)
            v = m.vertices
            q = np.sign(v) * np.abs(v) ** 0.73 * rng.uniform(0.90, 1.08, (len(v), 1))
            tr = Rotation.from_euler(
                "XYZ",
                [0.47 * rng.normal(), 0.41 * rng.normal(), alpha + 1.15 * rng.normal()],
            ).as_matrix()
            xyz = (q * [0.029, 0.018, 0.017]) @ tr.T + c
            xyz[:, 2] = np.maximum(0.0031, xyz[:, 2])
            limit = 0.059 + xyz[:, 2] * (0.113 - 0.064) / 0.092
            xyz[:, :2] *= np.minimum(1.0, limit / np.linalg.norm(xyz[:, :2], axis=1))[
                :, None
            ]
            surface(
                s.s,
                f"/World/Reserve/chunk{j}_{i}",
                xyz * [0.86, 0.86, 1.0] + [0.280, -0.056, FLOOR],
                m.faces,
                pork,
                np.c_[
                    0.10 * q[:, 0] + 0.045 * (q[:, 1] - q[:, 2]),
                    0.75 + 0.055 * (q[:, 1] + q[:, 2]),
                ]
                + rng.uniform([0, -0.08], [1, 0.08]),
            )
    # Twine cones, blue deli paper and a lidded storage pan.
    for i in range(2):
        p = [0.045 + i * 0.081, -0.339, FLOOR]
        for z in (0.002, 0.083):
            s.disk(np.array(p) + [0.0, 0.0, z], 0.035, 0.004, TEAL)
        revolve(
            s,
            p,
            [
                (0.011, 0.0),
                (0.032, 0.004),
                (0.027, 0.079),
                (0.011, 0.089),
                (0.01, 0.089),
                (0.01, 0.0),
            ],
            (0.78, 0.695, 0.48),
            "",
        )
        for z in np.arange(32):
            s.disk(
                np.array(p) + [0.0, 0.0, 0.006 + z * 0.0023],
                0.0324 - z * 0.00015,
                0.0009,
                (0.85, 0.774, 0.564),
                "",
                n=32,
            )
    for j in range(13):
        s.box(
            [0.206 + 0.0005 * np.sin(j), -0.381, FLOOR + 0.001 + j * 0.0014],
            [0.139, 0.207, 0.0014],
            (0.083, 0.169 + 0.003 * j, 0.236),
            "",
        )
    s.box([0.352, 0.21, FLOOR + 0.054], [0.29, 0.188, 0.107], (0.64, 0.697, 0.663), "")
    s.box([0.352, 0.21, FLOOR + 0.11], [0.303, 0.198, 0.012], TEAL, "")
    s.box([0.352, 0.21, FLOOR + 0.117], [0.272, 0.168, 0.004], (0.065, 0.139, 0.122), "")


def cleaver(s, steel):
    v, f = wedge()
    st = np.column_stack([v[:, 1] / SPAN + 0.5, v[:, 2] / WIDTH])
    blade = surface(s.s, "/World/cleaver/steel", v, f, steel, st)
    blade.SetNormalsInterpolation("uniform")
    blade.GetNormalsAttr().Set(tm.Trimesh(v, f, process=False).face_normals.astype("f"))
    s.parent = "/World/cleaver"
    s.box([0.00091, 0.0, WIDTH - 0.0011], [0.00252, SPAN, 0.0024], (0.17, 0.188, 0.203))
    s.box([0.0, 0.0, 0.00023], [0.00024, SPAN, 0.00045], (0.78, 0.81, 0.84))
    s.box([0.00132, 0.0, 0.013], [0.0007, SPAN, 0.00038], (0.48, 0.51, 0.53))
    # Peened pins through the grip and a darkened bolster.
    for side in (-1.0, 1.0):
        for y in (-0.043, 0.043):
            pin = tm.creation.cylinder(radius=0.0024, height=0.0005, sections=24)
            v = pin.vertices[:, [2, 0, 1]] + [side * 0.014, y, 0.0]
            s.mesh(v @ TWIST.T + GRIP, pin.faces, (0.68, 0.45, 0.18), "metal")
    s.box([0.014, 0.099, 0.075], [0.029, 0.016, 0.012], (0.171, 0.188, 0.193))
