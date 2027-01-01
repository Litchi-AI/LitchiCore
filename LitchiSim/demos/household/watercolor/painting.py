"""Project conserved, paper-local dye fields onto fixed paper grain in OVRTX."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, UsdGeom, Vt
from scipy.ndimage import gaussian_filter, map_coordinates

from .appearance import COLOURS, cold_press, detail, linear, relief, texture
from .color import CONCENTRATION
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


# 3936 x 3360 texels on the postcard. Reuse a half-sheet pulp field across
# the four quadrants. Only new, touched tiles need another place in the atlas.
PPM = 16


def fibres(shape, tissue):
    rng = np.random.default_rng(873 if tissue else 280)
    noise = rng.standard_normal(shape, dtype=np.float32)

    def band(sigma):
        a = gaussian_filter(noise, sigma, mode="wrap")
        return a / a.std()

    pulp = 0.64 * band((2.6, 3.1)) + 0.30 * band((0.62, 1.9)) + 0.12 * noise
    if tissue:
        y, x = np.indices(shape) * (2 * np.pi / (2.6 * PPM))
        pulp += 0.7 * np.cos(x + y) * np.cos(y - x)
    return pulp, noise


def _coating(pulp, fibre, load, colors, tissue):
    # The fixed wash concentration lets us recover the single water field
    # from the sum of tracer increments. Do not count one volume per dye.
    density = load.sum(-1)
    depth = density / CONCENTRATION
    wet = -np.expm1(-depth / (0.00016 if tissue else 0.0000095))
    grain = np.clip(1.0 - 0.19 * pulp + 0.065 * fibre, 0.32, 1.8)
    # Accentuate the meniscus only along occupied, steep film gradients.
    dy, dx = np.gradient(depth * 1e6)
    edge = np.minimum(1.0, np.hypot(dx, dy) / 1.25) * wet
    cover = -np.expm1(-4600 * density * grain * (1 + 1.65 * edge))
    stock = [0.80, 0.80, 0.73] if tissue else [0.79, 0.762, 0.697]
    base = (1 + 0.042 * pulp + 0.023 * fibre)[..., None] * stock
    pigment = blend(load, colors) * (1 - 0.17 * wet - 0.35 * edge + 0.055 * pulp)[..., None]
    albedo = (base + (pigment - base) * cover[..., None]).clip(0, 1)
    rgb = np.where(albedo > 0.0031308, 1.055 * albedo ** (1 / 2.4) - 0.055, albedo * 12.92)
    rough = 0.75 + 0.047 * pulp - (0.27 if tissue else 0.58) * wet
    normal = relief(pulp * (1 - 0.74 * wet) + depth * 17000, 0.67)
    packed = np.dstack((rgb, normal, rough))
    return np.rint(255 * packed.clip(0, 1)).astype(np.uint8)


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
    """Return linear RGB float32 tiles, their timeline, tile size and padding."""
    rng = np.random.default_rng(281 + key)
    pixels = 6
    if key == PAPER:
        sheet = cold_press(rng, pixels, blank=True)
        columns, rows = 18, 15
    else:
        n = rng.standard_normal((300, 552))
        sheet = (1.0 + 0.029 * n)[..., None] * np.array([0.905, 0.885, 0.787])
        columns, rows = 6, 3
    h, w = sheet.shape[:2]
    noise = rng.standard_normal((h, w))
    grain = np.maximum(0.32, 1.0 + 0.105 * noise + 0.53 * gaussian_filter(noise, 1.22))

    def shade(v, u, load, inks):
        base = sheet[v, u]
        if load is not None:
            base = reflectance(base, grain[v, u], load, inks)
        return np.clip(base, 0.0, 1.0).astype("f")

    return _tiles(data, times, key, (w, h), (columns, rows), pixels, 4, shade)


def _coated_frames(data, times, key):
    if key == PAPER:
        w, h = np.array(SIZE[:2]) * PPM
        columns, rows = 48, 40
    else:
        w, h = 92 * PPM, 50 * PPM
        columns, rows = 16, 10
    pulp, fibre = fibres((h // 2, w // 2), key != PAPER)

    def shade(v, u, load, inks):
        if load is None:
            load = np.zeros((*u.shape, len(inks)))
        q = v % pulp.shape[0], u % pulp.shape[1]
        return _coating(pulp[q], fibre[q], load, inks, key != PAPER)

    return _tiles(data, times, key, (w, h), (columns, rows), PPM, 6, shade, full_page=True)


def _tiles(data, times, key, size, grid, pixels, pad, shade, *, full_page=False):
    w, h = size
    columns, rows = grid
    if key == PAPER:
        sub, origin = data["deposited"], data["stock_origin"]
    else:
        sub, origin = data["blotted"], data["towel_origin"]
    density = np.zeros((*sub.shape[1:], len(sub)))
    tw, th = w // columns, h // rows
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
        # A selected garden shot may start on an already painted page.
        if not len(indices) or (k == 0 and full_page):
            start, end = (0, 0), (columns, rows)
        for y in range(start[1], end[1]):
            for x in range(start[0], end[0]):
                u = np.clip(xx + x * tw, 0, w - 1)
                v = np.clip(yy + y * th, 0, h - 1)
                if not len(indices):
                    load = None
                else:
                    coords = [
                        ((v + 0.5 - h / 2) * M / pixels - origin[1]) / dx - 0.5,
                        ((u + 0.5 - w / 2) * M / pixels - origin[0]) / dx - 0.5,
                    ]
                    load = np.stack(
                        [map_coordinates(ch, coords, order=1) for ch in np.moveaxis(density, -1, 0)],
                        axis=-1,
                    )
                mapping[y, x] = len(tiles)
                tiles.append(shade(v, u, load, inks))
        timeline.append((k, mapping.copy()))
    return tiles, timeline, tw, th, pad


def write_sheet(sc, data, times, key):
    directory = Path(sc.s.GetRootLayer().realPath).parent
    tiles, timeline, w, h, pad = _coated_frames(data, times, key)
    rows, cols = timeline[0][1].shape
    a = int(np.ceil(np.sqrt(len(tiles))))
    b = (len(tiles) + a - 1) // a
    sw, sh = w + 2 * pad, h + 2 * pad
    name = "paper" if key == PAPER else "blotter"
    for channel, channels in (("diffuseColor", slice(3)), ("normal", slice(3, 6)), ("roughness", slice(6, 7))):
        atlas = np.zeros((b * sh, a * sw, 3), np.uint8)
        for i, im in enumerate(tiles):
            y, x = divmod(i, a)
            atlas[y * sh : y * sh + sh, x * sw : x * sw + sw] = im[..., channels]
        Image.fromarray(atlas[::-1]).save(directory / f"{name}_{channel}.png", compress_level=1)
    parent = sc.anchor(sc.m.body(name).id)
    c = (0.8, 0.78, 0.72)
    if key == PAPER:
        sc.parent = parent
        sc.box([0, 0, -0.000018], [SIZE[0] * M, SIZE[1] * M, 0.000684], c, "rubber")
    z = 0.00036 if key == PAPER else 0.00303
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    j, i = np.mgrid[:rows, :cols]
    grid = np.stack([i, j], axis=-1).reshape(-1, 1, 2) + unit
    xy = (grid - [cols / 2, rows / 2]) * [w, h] * (M / PPM)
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
            texture(sc, mesh, uv, kind, c, 0.68).Set(f"./{name}_diffuseColor.png")
            for channel in ("normal", "roughness"):
                detail(sc, c, kind, channel, f"{name}_{channel}.png")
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
