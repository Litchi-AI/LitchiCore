"""Stationary baize, polished resin and woodgrain in local coordinates."""

import itertools
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, UsdShade
from scipy.ndimage import gaussian_filter

from demos.industrial.measure_board.finishes import Shop, printed, setup
from litchisim.render.ovrtx.workshop import Workshop, verts

from .scene import SPOTS, M, R

FELT = (0.026, 0.173, 0.091)
RAIL = (0.022, 0.155, 0.078)
DARK = (0.019, 0.012, 0.008)
BRASS = (0.64, 0.359, 0.113)
PEARL = (0.88, 0.802, 0.592)
WALNUT = (0.147, 0.041, 0.013)
BROWN = (0.19, 0.051, 0.02)
WRAP = (0.029, 0.03, 0.03)
MAPLE = (0.766, 0.525, 0.275)
ROOT = "/World"


def scale(sc, c, kind, mult):
    mat = sc.coat(c, kind)
    sh = UsdShade.Shader.Get(sc.s, mat.GetPath().AppendChild("diffuseColor"))
    sh.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((*mult, 1.0))


class Room(Shop):
    def __init__(self, path, model, poses):
        Workshop.__init__(self, path, len(poses))
        self.s.SetDefaultPrim(self.s.GetPrimAtPath(ROOT))
        self.m = model
        self.poses = poses
        self.fps = 25.0
        self.finishes = {}
        self.bound = set()
        self.finishes[BRASS, "metal"] = (
            0.14,
            {"maps": "mould", "rough": 0.27, "metal": 0.76},
        )
        self.finishes[DARK, ""] = (0.13, {"maps": "mould", "rough": 0.43})
        self.finishes[WRAP, ""] = (0.058, {"maps": "mould", "rough": 0.77})
        for c, tint, sz in [
            (WALNUT, (0.395, 0.231, 0.139), 0.47),
            (BROWN, (0.252, 0.085, 0.035), 0.31),
            (MAPLE, (1.19, 1.08, 0.96), 0.27),
        ]:
            setup(self, self.coat(c, ""), maps="oak", rough=0.27, coat=0.24)
            scale(self, c, "", tint)
            self.finishes[c, ""] = (sz, {})
            self.bound.add((c, ""))
        self.baize(Path(path).parent)

    def baize(self, folder):
        rng = np.random.default_rng(6318)
        grain = rng.normal(size=(1024, 1024))
        y, x = np.mgrid[0:1024, 0:1024]
        nap = gaussian_filter(grain, (1.8, 0.55), mode="wrap")
        spots = gaussian_filter(grain, 14, mode="wrap")
        h = (
            0.13 * grain
            + 0.18 * nap
            + 0.32 * spots
            + 0.044 * np.sin(2 * np.pi * (x + 2 * y) / 4)
        )
        c = np.clip(np.array([37.0, 107.0, 78.0]) * (1 + h[..., None]), 0, 255)
        p = folder / "worsted.png"
        Image.fromarray(c.astype("uint8")).save(p)
        for color, sz in [(FELT, 0.24), (RAIL, 0.245)]:
            self.finishes[color, ""] = (sz, {"albedo": p, "rough": 0.93})


def label(number, color):
    # Two medallions on the equator. The equirectangular decal turns with the rigid body.
    w, h = 2048, 1024
    cream = (250, 242, 216)
    im = Image.new("RGB", (w, h), cream if number > 8 or not number else color)
    pen = ImageDraw.Draw(im)
    if number > 8:
        pen.rectangle((0, 338, w, 686), fill=color)
    if not number:
        for x, y in [
            (512, 512),
            (1536, 512),
            (1024, 512),
            (10, 512),
            (2037, 512),
            (1024, 42),
            (1024, 982),
        ]:
            if y != 512:
                pen.rectangle(
                    [0, 0 if y == 42 else 1006, w, 18 if y == 42 else h],
                    fill=(163, 29, 20),
                )
            else:
                pen.ellipse((x - 20, y - 20, x + 20, y + 20), fill=(163, 29, 20))
        return im
    for f in ["arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]:
        try:
            font = ImageFont.truetype(f, 135 if number < 10 else 116)
            break
        except OSError:
            font = None
    if font is None:
        font = ImageFont.load_default(size=110)
    for u in (w // 4, 3 * w // 4):
        pen.ellipse((u - 108, 405, u + 108, 619), fill=cream)
        box = pen.textbbox((0, 0), str(number), font=font)
        pen.text(
            (u - (box[0] + box[2]) / 2, 512 - (box[1] + box[3]) / 2),
            str(number),
            font=font,
            fill=(20, 15, 10),
        )
    return im


def spheres(sc):
    from scipy.spatial.transform import Rotation

    uv = np.stack(
        np.meshgrid(np.linspace(0, 1, 129), np.linspace(0, 1, 81)), axis=-1
    ).reshape(-1, 2)
    u = 2 * np.pi * uv[:, 0]
    v = np.pi * (uv[:, 1] - 0.5)
    normals = np.c_[np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)]
    i = np.arange(80 * 129)
    i = i[i % 129 < 128]
    faces = np.vstack([np.c_[i, i + 1, i + 129], np.c_[i + 1, i + 130, i + 129]])
    colors = [
        (0, (250, 242, 216)),
        (10, (20, 66, 146)),
        (3, (184, 35, 22)),
        (11, (182, 31, 17)),
        (4, (78, 40, 125)),
    ]
    for name, (n, col), angles in zip(
        SPOTS,
        colors,
        [(24, 56, 20), (-8, 65, -80), (-6, 11, 63), (35, -24, 72), (35, 17, 31)],
        strict=True,
    ):
        body = sc.anchor(sc.m.body(name).id)
        a = Rotation.from_euler("xyz", angles, degrees=True).apply(normals)
        paint = (0.81, 0.73, 0.6 + n * 0.01)
        mesh = sc.geo(a * (R * M), faces, paint, "", body)
        mesh.SetNormalsInterpolation("vertex")
        mesh.CreateNormalsAttr(verts(a))
        printed(sc, mesh, paint, uv, label(n, col), name + ".png", 0.119, coat=0.43)


def cue(sc):
    sc.parent = sc.anchor(sc.m.body("cue").id)
    ebony = (0.009, 0.008, 0.011)
    blue = (0.023, 0.162, 0.29)
    # Radius and axial distance, from leather tip to rubber bumper.
    profile = [
        (0, 0.1, blue),
        (0.45, 3.9, blue),
        (1.8, 6.28, blue),
        (2.1, 6.3, DARK),
        (6, 6.3, PEARL),
        (26, 6.35, MAPLE),
        (133, 7.25, MAPLE),
        (615, 7.25, MAPLE),
        (724, 9.9, DARK),
        (729, 10, BRASS),
        (731, 10, ebony),
        (741, 10.1, PEARL),
        (743, 10.2, ebony),
        (757, 10.4, BROWN),
        (907, 13.88, ebony),
        (917, 14.1, BRASS),
        (920, 14.1, ebony),
        (926, 14.25, PEARL),
        (929, 14.49, ebony),
        (943, 15.3, WRAP),
        (1328, 15.8, ebony),
        (1336, 15.8, PEARL),
        (1339, 15.8, ebony),
        (1350, 15.8, BROWN),
        (1417, 15.8, BRASS),
        (1421, 15.8, ebony),
        (1435, 15.8, PEARL),
        (1442, 15.8, DARK),
        (1455, 14, DARK),
        (1458, 0.2, DARK),
    ]
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    for (x, r, c), (x2, r2, _) in itertools.pairwise(profile):
        v = np.vstack(
            [
                np.c_[np.full_like(t, -a), b * np.cos(t), b * np.sin(t)]
                for a, b in [(x, r), (x2, r2)]
            ]
        )
        i = np.arange(len(t))
        j = (i + 1) % len(t)
        f = np.vstack([np.c_[i, i + 64, j], np.c_[j, i + 64, j + 64]])
        sc.mesh(v * M, f, c, "metal" if c == BRASS else "", smooth=True)
    for s in np.arange(4) * np.pi / 2:
        for span, reach, c in [(0.33, 122, PEARL), (0.25, 103, DARK)]:
            x = np.linspace(904 - reach, 904, 24)
            y = (x - x[0]) / (x[-1] - x[0])
            t = (s + y[:, None] * np.array([-span, span])).ravel()
            xx = np.repeat(x, 2)
            rr = 10.4 + (xx - 757) * 3.48 / 150 + 0.05 + (c == DARK) * 0.025
            v = np.c_[-xx, rr * np.cos(t), rr * np.sin(t)]
            i = np.arange(0, len(v) - 2, 2)
            sc.mesh(
                v * M,
                np.vstack([np.c_[i, i + 2, i + 1], np.c_[i + 1, i + 2, i + 3]]),
                c,
            )
    sc.parent = ROOT
