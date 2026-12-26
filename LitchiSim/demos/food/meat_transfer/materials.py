"""Procedural end grain, fine saw marks and marbling in material coordinates."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, UsdShade
from scipy.ndimage import gaussian_filter

from demos.food.lime_slicing.citrus import material
from litchisim.engine.backend.custom.stock_topology import SLOTS


def maps(stage, source):
    folder = Path(source).with_suffix("").with_name(Path(source).stem + "_maps")
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(2175)

    def grid(h, w):
        return np.meshgrid(
            np.linspace(-1.0, 1.0, w, dtype="f"), np.linspace(1.0, -1.0, h, dtype="f")
        )

    def noise(sigma):
        f = gaussian_filter(rng.standard_normal(x.shape, dtype="f"), sigma)
        return f / np.maximum(f.std(), 1.0e-6)

    def bake(name, base, depth, rough, metal=0.0):
        Image.fromarray(np.uint8(np.clip(base, 0, 255))).save(folder / f"{name}.png")
        gy, gx = np.gradient(depth)
        n = np.stack([-gx, gy, np.ones_like(gx)], axis=-1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        Image.fromarray(np.uint8(127.5 + 127.5 * n)).save(folder / f"{name}_n.png")
        mat = material(stage, folder, name, rough)
        surf = UsdShade.Shader.Get(stage, mat.GetPath().AppendChild("surface"))
        surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        return mat

    x, y = grid(1536, 1536)
    drift = noise(47)
    grain = noise(0.68)
    stain = noise(14.0)
    r = np.hypot(0.94 * x + 0.14, y + 0.07)
    w = r + 0.008 * drift + 0.003 * stain + 0.017 * np.sin(12 * r + drift * 0.3)
    ring = np.sin(211 * w + 1.4 * np.sin(22 * w))
    scorches = Image.new("L", (1536, 1536))
    draw = ImageDraw.Draw(scorches)
    for i in range(2900):
        heading = rng.normal(0.12, 0.12) if i % 4 else rng.uniform(0, 6.28)
        u = rng.normal(799, 179)
        v = rng.normal(487, 201)
        length = rng.uniform(20, 275)
        draw.line(
            [
                u - length * np.sin(heading),
                v - length * np.cos(heading),
                u + length * np.sin(heading),
                v + length * np.cos(heading),
            ],
            fill=int(rng.uniform(55, 239)),
            width=1 + (i % 5 == 0),
        )
    scars = np.asarray(scorches, dtype="f") / 255.0
    wear = np.exp(-2.4 * ((x - 0.08) ** 2 + (y - 0.28) ** 2))
    shade = (
        8 * ring
        - 17 * (ring > 0.8)
        + 4 * drift
        + 4 * grain
        + 3 * stain
        - 34 * scars
        + 21 * wear
        - 31 * np.hypot(x, y) ** 4
    )
    wood = bake(
        "endgrain",
        [148.0, 97.0, 57.0] + shade[..., None] * [1.0, 0.94, 0.64],
        -0.38 * scars + 0.034 * grain + 0.05 * ring,
        0.53,
    )

    x, y = grid(1024, 1024)
    broad = noise(27)
    shape = noise((11, 23))
    grain = noise((0.85, 4.2))
    fleck = noise(0.55)
    split = y + 0.19 * np.sin(x * 4.0) + 0.07 * broad + 0.05 * shape + 0.012 * grain
    seams = np.exp(-30 * np.abs(split - 0.35)) + 0.8 * np.exp(
        -43 * np.abs(split + 0.57)
    )
    fat = np.maximum(np.clip((split - 0.68) * 14, 0, 1) * 0.88, np.clip(seams, 0, 1))
    threads = np.exp(-np.square(shape / 0.13)) * np.clip(0.37 + 0.32 * broad, 0, 0.78)
    fat = np.maximum(fat, threads)
    c = (
        13 * broad
        + 7 * shape
        + 5 * grain
        + 3 * fleck
        + 3 * np.sin(237 * y + 5 * broad + 1.3 * grain)
    )
    base = [186.0, 89.0, 91.0] + c[..., None] * [0.89, 0.85, 0.72]
    pork = bake(
        "marble",
        base + (np.array([245.0, 212.0, 191.0]) - base) * fat[..., None],
        0.062 * grain + 0.04 * fleck + 0.36 * fat,
        0.32,
    )
    x, y = grid(512, 1024)
    fine = noise((0.23, 16.0))
    cloud = noise(21)
    shade = 4 * fine + 2 * cloud + 22 * np.exp(-60 * (y + 0.94) ** 2)
    steel = bake(
        "brushed",
        [190.0, 198.0, 202.0] + shade[..., None],
        0.018 * fine + 0.016 * cloud,
        0.29,
        0.82,
    )
    return wood, pork, steel


def plating(pieces):
    vertices = []
    faces = []
    atlas = []
    count = 0
    for label, x, rest, tri, _ in pieces:
        # A skewed projection wraps the seam across the top and the cut.
        # The coordinates travel with the material, including removed voxels.
        u, v, w = rest.T
        phase = label // SLOTS
        st = np.column_stack(
            [
                0.5 + u / 0.105 + 0.24 * v / 0.045 + 0.041 * phase,
                0.49 + 0.67 * v / 0.047 + 0.82 * (w - 0.015) / 0.04 - 0.115 * phase,
            ]
        )
        vertices.append(x)
        faces.append(tri + count)
        atlas.append(st)
        count += len(rest)
    return np.vstack(vertices), np.vstack(faces), np.vstack(atlas)
