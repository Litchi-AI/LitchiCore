"""Project conserved, paper-local dye fields onto fixed paper grain in OVRTX."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, UsdGeom, Vt
from scipy.ndimage import gaussian_filter, map_coordinates

from .appearance import COLOURS, cold_press, linear, texture
from .scene import SIZE, M
from .wash import PAPER


def dyes(pans):
    return np.log(
        np.array([linear(COLOURS[i]) for i in pans]).reshape(-1, 3).clip(0.002, 1.0)
    )


def blend(mass, log_rgb):
    # Subtractive colour approximation. Every channel is an actual dye mass.
    amount = mass.sum(-1, keepdims=True)
    return np.exp((mass @ log_rgb) / np.maximum(amount, 1e-24))


def reflectance(base, grain, load, colors):
    density = load.sum(-1)
    coverage = -np.expm1(-3800.0 * density * grain)
    return base + (blend(load, colors) - base) * coverage[..., None]


def delta_frames(data, times, key):
    # The renderer only consumes the sparse increments on the receiving
    # surface. No trajectory, dip count or planned drawing enters the image.
    counts = data["patches"]
    starts = np.r_[0, np.cumsum(counts[:, 2])]
    ends = np.searchsorted(
        counts[:, 0], np.rint(times * data["film_hz"]).astype(int), side="right"
    )
    prev = 0
    for k, end in enumerate(ends):
        collect = []
        for j in range(prev, end):
            if counts[j, 1] == key:
                collect.append(np.arange(starts[j], starts[j + 1]))
        prev = end
        if k == 0 or collect:
            yield k, np.concatenate(collect) if collect else np.zeros(0, int)


def frames(data, times, key):
    rng = np.random.default_rng(281 + key)
    pixels = 6
    if key == PAPER:
        sheet = cold_press(rng, pixels, blank=True)
        sub = data["deposited"]
        origin = data["stock_origin"]
        columns, rows = 18, 15
    else:
        n = rng.standard_normal((300, 552))
        sheet = (1.0 + 0.029 * n)[..., None] * np.array([0.905, 0.885, 0.787])
        sub = data["blotted"]
        origin = data["towel_origin"]
        columns, rows = 6, 3
    h, w = sheet.shape[:2]
    noise = rng.standard_normal((h, w))
    grain = np.maximum(0.32, 1.0 + 0.105 * noise + 0.53 * gaussian_filter(noise, 1.22))
    density = np.zeros((*sub.shape[1:], len(sub)))
    tw, th = w // columns, h // rows
    pad = 4
    inks = dyes(data["pans"])
    dx = float(data["dx"])
    mapping = np.zeros((rows, columns), int)
    tiles = []
    timeline = []
    yy, xx = np.mgrid[-pad : th + pad, -pad : tw + pad]
    for k, indices in delta_frames(data, times, key):
        if len(indices):
            loc = data["pixels"][indices]
            a, b = np.divmod(loc, density.shape[1])
            np.add.at(density, (a, b), data["masses"][indices] / dx**2)
            low = (np.array([b.min(), a.min()]) - 2) * dx + origin
            high = (np.array([b.max(), a.max()]) + 3) * dx + origin
            start = np.maximum(
                0,
                np.floor((low * pixels / M + [w / 2, h / 2] - pad) / [tw, th]).astype(
                    int
                ),
            )
            end = np.minimum(
                [columns, rows],
                np.ceil((high * pixels / M + [w / 2, h / 2] + pad) / [tw, th]).astype(
                    int
                ),
            )
        else:
            start, end = (0, 0), (columns, rows)
        for y in range(start[1], end[1]):
            for x in range(start[0], end[0]):
                u = np.clip(xx + x * tw, 0, w - 1)
                v = np.clip(yy + y * th, 0, h - 1)
                base = sheet[v, u]
                if len(indices):
                    coords = [
                        ((v + 0.5 - h / 2) * M / pixels - origin[1]) / dx - 0.5,
                        ((u + 0.5 - w / 2) * M / pixels - origin[0]) / dx - 0.5,
                    ]
                    load = np.stack(
                        [
                            map_coordinates(ch, coords, order=1)
                            for ch in np.moveaxis(density, -1, 0)
                        ],
                        axis=-1,
                    )
                    base = reflectance(base, grain[v, u], load, inks)
                mapping[y, x] = len(tiles)
                tiles.append(np.clip(base, 0.0, 1.0).astype("f"))
        timeline.append((k, mapping.copy()))
    return tiles, timeline, tw, th, pad


def write_sheet(sc, data, times, key):
    directory = Path(sc.s.GetRootLayer().realPath).parent
    tiles, timeline, w, h, pad = frames(data, times, key)
    rows, cols = timeline[0][1].shape
    a = int(np.ceil(np.sqrt(len(tiles))))
    b = (len(tiles) + a - 1) // a
    sw, sh = w + 2 * pad, h + 2 * pad
    atlas = np.zeros((b * sh, a * sw, 3), np.uint8)
    for i, im in enumerate(tiles):
        y, x = divmod(i, a)
        rgb = np.where(im > 0.0031308, 1.055 * im ** (1 / 2.4) - 0.055, im * 12.92)
        atlas[y * sh : y * sh + sh, x * sw : x * sw + sw] = np.rint(rgb * 255).astype(
            "uint8"
        )
    name = "paper" if key == PAPER else "blotter"
    file = f"{name}_diffuseColor.png"
    Image.fromarray(atlas[::-1]).save(directory / file, compress_level=2)
    parent = sc.anchor(sc.m.body(name).id)
    c = (0.8, 0.78, 0.72)
    if key == PAPER:
        sc.parent = parent
        sc.box([0, 0, -0.000018], [SIZE[0] * M, SIZE[1] * M, 0.000684], c, "rubber")
    z = 0.00036 if key == PAPER else 0.00303
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    j, i = np.mgrid[:rows, :cols]
    grid = np.stack([i, j], axis=-1).reshape(-1, 1, 2) + unit
    xy = (grid - [cols / 2, rows / 2]) * [w, h] * (M / 6)
    vertices = np.c_[xy.reshape(-1, 2), np.full(rows * cols * 4, z)]
    faces = (
        np.array([[0, 1, 2], [0, 2, 3]]) + 4 * np.arange(rows * cols)[:, None, None]
    ).reshape(-1, 3)
    # Each solved sample is a single planar mesh referencing persistent tiles.
    kind = name + "Tint"
    for i, (when, indices) in enumerate(timeline):
        ix, iy = indices.ravel() % a, indices.ravel() // a
        origin = np.stack((ix * sw, iy * sh), axis=-1)[:, None, :]
        uv = ((origin + pad + unit * [w, h]) / [a * sw, b * sh]).reshape(-1, 2)
        mesh = sc.geo(vertices, faces, c, kind, parent)
        if not i:
            texture(sc, mesh, uv, kind, c, 0.68).Set("./" + file)
        else:
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            )
            st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, "f")))
        visible = mesh.CreateVisibilityAttr()
        visible.Set("invisible")
        visible.Set("invisible", -1)
        visible.Set("inherited", int(when))
        if i + 1 < len(timeline):
            visible.Set("invisible", int(timeline[i + 1][0]))
