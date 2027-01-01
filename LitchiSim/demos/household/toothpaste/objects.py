"""Toiletries in local millimetres. The tube flank follows the passive squeeze joint."""

import numpy as np
from pxr import UsdShade
from scipy.interpolate import PchipInterpolator

from demos.household.bead_sweeping.tools import panels, rounded
from litchisim.render.ovrtx.workshop import tube, verts

from .finishes import coordinates, normals, texture
from .scene import HEAD, HOLE, TIP, TOP, M
from .tufts import DIAMETER, FILAMENTS, modes, recess, sockets

WHITE = (0.85, 0.854, 0.8)
VIOLET = (0.193, 0.061, 0.42)
LILAC = (0.505, 0.251, 0.745)
SLATE = (0.047, 0.058, 0.066)


def profile(stations, n=80, power=1.0):
    x, y, z = np.asarray(stations).T[:, :, None]
    a = np.arange(n) * 2 * np.pi / n

    def wave(c):
        return np.sign(c) * np.abs(c) ** power

    return np.stack(
        np.broadcast_arrays(x, y * wave(np.cos(a)), z * wave(np.sin(a))), axis=-1
    )


def lathe(sc, rows, c, axis=0):
    p = profile([(x, r, r) for x, r in rows])
    sc.mesh(
        np.roll(p, axis, axis=-1).reshape(-1, 3) * M,
        panels(*p.shape[:2], caps=True),
        c,
        smooth=True,
    )


def accessories(sc):
    sc.parent = sc.anchor(sc.m.body("cup").id)
    lathe(
        sc,
        [
            (0, 28),
            (1, 29.7),
            (2, 30),
            (103, 35.95),
            (105, 36),
            (105.9, 35.6),
            (106, 34.7),
            (105.6, 33.7),
            (104, 33.3),
            (6, 27.6),
            (4, 26),
            (3, 22),
        ],
        SLATE,
        2,
    )
    sc.parent = sc.anchor(sc.m.body("cap").id)
    lathe(
        sc,
        [
            (0, 8.2),
            (0.45, 9.1),
            (0.9, 9.32),
            (13.4, 9.32),
            (14, 8.85),
            (14, 7.95),
            (13.4, 7.7),
            (1.8, 7.7),
            (1.55, 7.15),
        ],
        WHITE,
        2,
    )
    for a in np.linspace(0, 2 * np.pi, 64, endpoint=False):
        sc.disk(
            [0.00928 * np.cos(a), 0.00928 * np.sin(a), 0.00725],
            0.00028,
            0.0115,
            WHITE,
            "",
            n=7,
        )
    a = np.linspace(0, 10 * np.pi, 330)
    thread = np.c_[7.56 * np.cos(a), 7.56 * np.sin(a), 2.5 + 0.31 * a]
    sc.mesh(*tube(thread * M, 0.00044), WHITE, smooth=True)


def finish(sc, color, kind, rough):
    mat = sc.coat(color, kind)
    surface = UsdShade.Shader.Get(sc.s, mat.GetPath().AppendChild("surface"))
    surface.GetInput("roughness").Set(rough)
    return surface


def print_sleeve(sc, mesh, uv, base):
    """Two registration-aligned panels with a satin overprint on soft laminate."""
    from PIL import Image, ImageDraw, ImageFont

    tile = Image.new("RGB", (4096, 2048), (243, 245, 239))
    d = ImageDraw.Draw(tile)
    ink, sea = "#103854", "#078978"

    def label(x, y, text, size, color):
        d.text((x, y), text, font=ImageFont.load_default(size=size),
               fill=color, anchor="lm")

    def wave(y):
        return int(2800 + 310 * np.cos(.0026 * y + .37))

    for start, color in [(0, "#d1ece4"), (82, "#65d4c2"), (178, sea),
                         (340, "#daeedd"), (361, "#126081"), (395, ink)]:
        pts = [(wave(y) + start, y) for y in range(2049)]
        d.polygon(pts + [(4096, 2048), (4096, 0)], color)
    for i in range(7):
        d.line([(wave(y) + 444 + i*35, y) for y in range(2049)],
               fill="#2a5570", width=5)
    d.rounded_rectangle((255, 395, 348, 1614), 42, fill=sea)
    label(510, 863, "mint", 782, ink)
    label(555, 1362, "F R E S H    G E L", 126, sea)
    label(555, 1562, "TOOTHPASTE     /     50 mL", 78, ink)
    label(3340, 1102, "COOL", 155, "white")
    label(3368, 1270, "M I N T", 81, "#93e3cd")
    d.line((530, 1760, 2260, 1760), fill=sea, width=6)
    for x, y in [(1960, 1014), (2198, 1091)]:
        d.polygon([(x, y), (x+44, y-201), (x+349, y-313), (x+265, y-92)], sea)
        d.line((x, y, x+274, y-236), fill="white", width=13)
    mat = sc.coat(base, "sleeve")
    coordinates(mesh, uv)
    # Move the panels towards the flanks so the text is visible off-axis.
    pixels = np.roll(np.tile(np.asarray(tile), (2, 1, 1)), 345, axis=0)
    texture(sc, mat, "tube", "diffuseColor", pixels)
    rng = np.random.default_rng(631)
    ink = pixels[::2, ::2, 0] < 160
    grain = rng.standard_normal(ink.shape, dtype="f")
    texture(sc, mat, "tube", "roughness", 78 - 18 * ink + 4 * grain)
    texture(sc, mat, "tube", "normal", normals(.016 * grain + .10 * ink))


def sample(mesh, frame, p, wrap=True):
    # p is indexed by section then angle (or transverse bed coordinate).
    if wrap:
        dv = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)
    else:
        dv = -np.gradient(p, axis=1)
    norm = np.cross(dv, np.gradient(p, axis=0))
    size = np.linalg.norm(norm, axis=-1, keepdims=True)
    norm = np.where(size > 1.0e-16, norm / np.maximum(size, 1.0e-16), [0, 0, 1])
    mesh.GetPointsAttr().Set(verts(p.reshape(-1, 3)), frame)
    mesh.SetNormalsInterpolation("vertex")
    mesh.GetNormalsAttr().Set(verts(norm.reshape(-1, 3)), frame)


def squeeze_tube(sc):
    sc.parent = sc.anchor(sc.m.body("tube").id)
    # Flatten the heat seal, then taper back to the rigid shoulder.
    stations = np.array(
        [
            [-53, 18.8, 0.75],
            [-50, 18.9, 1.6],
            [-44, 18.9, 7.6],
            [-36, 19, 12.2],
            [-29, 19, 13],
            [40, 19, 13],
            [55, 18.9, 13],
            [62, 18.3, 12.9],
            [65, 17.8, 12.7],
        ]
    )
    x = np.linspace(-53, 65, 61)
    yz = PchipInterpolator(stations[:, 0], stations[:, 1:])(x)
    p = profile(np.c_[x, yz], 96, 0.63)
    f = panels(*p.shape[:2])
    mesh = sc.geo(None, f, WHITE, "sleeve", sc.parent)
    theta = (f % p.shape[1]) / p.shape[1]
    theta[(np.ptp(theta, axis=1) > 0.5)[:, None] & (theta == 0)] = 1.0
    uv = np.stack([(p.reshape(-1, 3)[f, 0] + 53) / 118, 1 - theta], axis=-1)
    print_sleeve(sc, mesh, uv, WHITE)

    def ease(x):
        t = np.clip(x, 0, 1)
        return t * t * (3 - 2 * t)

    panel = ease((51 - np.abs(p[..., 0])) / 21) * ease((-p[..., 1] - 2) / 14)
    for i, stroke in enumerate(sc.poses[:, 65]):
        q = p * M
        q[..., 1] += stroke * panel
        sample(mesh, i, q)
    rounded(sc, [-55.6, 0, 0], [6.8, 37.8, 1.5], 0.86, WHITE)
    for y in np.arange(-18, 18.5, 0.85):
        sc.disk([-0.0558, y * M, 0.00072], 0.00015, 0.0056, WHITE, "", axis="x", n=7)
    neck = profile(
        [
            [64.9, 17.8, 12.7],
            [65.65, 17.78, 12.71],
            [66.3, 17.4, 12.62],
            [74, 11.74, 10.2],
            [75.7, 10.1, 9.1],
            [76.1, 9, 9],
        ],
        96,
        np.linspace(0.63, 1.0, 6)[:, None],
    )
    sc.mesh(neck.reshape(-1, 3) * M, panels(*neck.shape[:2]), WHITE, smooth=True)
    lathe(
        sc,
        [
            (75.8, 8.8),
            (76.3, 9),
            (81.6, 9),
            (82, 8.7),
            (82, 6.2),
            (82.4, 5.5),
            (83, 5.0),
            (91.5, 5.0),
            (92.1, 5.43),
            (93.75, 5.43),
            (TIP, 5.17),
            (TIP, HOLE / M + 0.18),
            (TIP - 0.18, HOLE / M),
            (79, HOLE / M),
        ],
        WHITE,
    )
    a = np.linspace(0, 8.7 * np.pi, 428)
    ridge = np.c_[83 + 0.30 * a, 5 * np.cos(a), 5 * np.sin(a)]
    sc.mesh(*tube(ridge * M, 0.00054, 11), WHITE, smooth=True)


def toothbrush(sc, travel, young):
    sc.parent = sc.anchor(sc.m.body("brush").id)
    rounded(sc, [HEAD, 0, 0], [31, 13, 5], 5.65, WHITE, bevel=1.18)
    rounded(sc, [HEAD, 0, -2.31], [27, 10.5, 0.72], 4.85, VIOLET, bevel=0.26)
    control = np.array(
        [
            [-104, 4.75, 2.16],
            [-99, 4.3, 2.48],
            [-87, 3.75, 3.15],
            [-68, 4.13, 3.62],
            [-55, 4.95, 4.13],
            [-46, 7.4, 6.3],
            [-35, 9.9, 8.82],
            [-19, 10, 9],
            [25, 10, 9],
            [43, 9.8, 8.9],
            [54, 8.78, 8.1],
            [60, 6.3, 6.1],
            [62.5, 3.4, 3.4],
            [63, 0.5, 0.5],
        ]
    )
    x = np.linspace(-104, 63, 129)
    yz = PchipInterpolator(control[:, 0], control[:, 1:])(x)
    p = profile(np.c_[x, yz], 72, 0.69)
    f = panels(*p.shape[:2], caps=True)
    # Overmoulded soft grip flows along the sides into the purple neck.
    v = p.reshape(-1, 3)
    xc, _, zc = v[f].mean(axis=1).T
    pad = (
        (xc > -58)
        & (xc < 51)
        & (zc < 4.3 + 1.65 * np.cos(0.067 * xc))
        & (zc > -6.7 + 1.8 * np.sin(0.065 * xc))
    )
    accent = ((xc > -75) & (xc < -71.6)) | ((xc > -62) & (xc < 56) & (zc < -4.7))
    for mask, color in [
        (pad, VIOLET),
        (accent & ~pad, LILAC),
        (~(pad | accent), WHITE),
    ]:
        sc.mesh(v * M, f[mask], color, smooth=True)
    rounded(sc, [5, 0, -8.6], [88, 12, 2.8], 5.9, LILAC)
    for k in np.arange(-29, 23, 3.9):
        rounded(sc, [k, 0, 8.85], [1.85, 8, 0.96], 0.82, LILAC)
    bristles(sc, travel, young)


def bristles(sc, travel, young):
    """Clamp filament roots to the handle. Interpolate measured tip motion."""
    rng = np.random.default_rng(113)
    palette = [
        (0.88, 0.885, 0.837),
        (0.437, 0.347, 0.79),
        (0.204, 0.139, 0.506),
        (0.15, 0.49, 0.615),
    ]
    lines = [[] for _ in palette]
    mode, _, _ = modes(young)
    t = np.array([0.0, 0.28, 0.56, 0.82, 0.989, 1.0])
    shape = np.interp(t, np.linspace(0, 1, len(mode)), mode)
    weights = np.stack([shape, shape, t], axis=1)
    for n, (j, i, x, y) in enumerate(sockets()):
        group = (
            (2 if j in (1, 10) else 1) if i in (0, 4) else (3 if (j + i) % 6 < 2 else 0)
        )
        origin = np.array([HEAD + x, y])
        for k in range(FILAMENTS):
            r = 0.945 * np.sqrt((k + 0.5) / FILAMENTS)
            dist = r * np.array([np.cos(k * 2.4), np.sin(k * 2.4)])
            root = origin + 0.81 * dist
            tip = origin + 1.16 * dist + rng.normal(0, 0.035, 2)
            z = TOP - rng.uniform(0.0, 0.16) - recess(j, i)
            centre = np.column_stack(
                [root + (tip - root) * t[:, None], 2.48 + (z - 2.48) * t]
            )
            lines[group].append((n, centre))
    a = np.arange(6) * 2 * np.pi / 6
    ring = np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
    profile = np.array([1, 1, 1, 1, 0.98, 0.69]) * 0.5 * DIAMETER
    for color, group in zip(palette, lines, strict=True):
        owners, centres = zip(*group, strict=True)
        base = (
            np.asarray(centres)[:, :, None, :] * M
            + ring[None, None, :, :] * profile[None, :, None, None]
        )
        f = panels(len(t), len(a), caps=True)[None] + np.arange(len(group))[
            :, None, None
        ] * len(a) * len(t)
        mesh = sc.geo(None, f.reshape(-1, 3), color, "nylon", sc.parent)
        # Each filament keeps a column of colour in a nylon swatch as it flexes.
        finish(sc, color, "nylon", 0.265)
        u = (np.arange(len(group)) + 0.5) / len(group)
        st = np.stack(np.broadcast_arrays(u[:, None], .035 + .93 * t), axis=-1)
        coordinates(mesh, np.repeat(st, len(a), axis=1), "vertex")
        fade = np.linspace(1, 0, 128, dtype="f")[:, None, None]
        tint = rng.uniform(.81, 1.08, (1, len(group), 1)) * color
        tint = tint * (.81 + .19 * fade) + .16 * fade**5
        texture(sc, sc.coat(color, "nylon"), f"nylon{palette.index(color)}",
                "diffuseColor", 255 * tint**(1 / 2.2))
        mesh.SetNormalsInterpolation("vertex")
        radial = np.broadcast_to(ring, base.shape).copy()
        radial[:, -1, :, 2] = 2.5
        radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
        mesh.CreateNormalsAttr(verts(radial.reshape(-1, 3)))
        attr = mesh.GetPointsAttr()
        owners = np.asarray(owners)
        # Keep the resting coordinates until the first load.
        for frame, deflection in enumerate(travel):
            if 0 < frame < len(travel) - 1 and not np.any(
                travel[frame - 1 : frame + 2, owners]
            ):
                continue
            delta = deflection[owners, None, None, :] * weights[None, :, None, :]
            attr.Set(verts((base + delta).reshape(-1, 3)), frame)
