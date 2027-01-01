"""Object-local paper, swatches, pigments and lacquered handle. All patterns are procedural."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, UsdGeom, UsdShade, Vt
from scipy.ndimage import gaussian_filter, map_coordinates

from demos.household.toothpaste.objects import finish

from .scene import SIZE, M

# Tray order starts at its near left corner.
COLOURS = [
    "254746",
    "396968",
    "564c82",
    "4c5969",
    "431766",
    "853263",
    "b2174d",
    "b5373c",
    "df431d",
    "cf6231",
    "493e36",
    "2e5b7b",
    "312c61",
    "245942",
    "c17854",
    "91453f",
    "b82338",
    "863e3c",
    "c13c22",
    "e66b20",
    "975c38",
    "625675",
    "29426b",
    "198d53",
    "e58691",
    "95254d",
    "d63b42",
    "93a848",
    "f5a00b",
    "f8ac2e",
    "834526",
    "d0b995",
    "356988",
    "236134",
    "a1457d",
    "ec7588",
    "c63665",
    "d29e1a",
    "e99608",
    "e1bf33",
    "563322",
    "796054",
    "83a8c8",
    "89b231",
    "cd7894",
    "ab5078",
    "b22039",
    "dba514",
    "f7cf29",
    "fce2a8",
]


def linear(rgb):
    a = np.array(list(bytes.fromhex(rgb))) / 255.0
    return tuple(
        np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92).tolist()
    )


def encode(file, values):
    v = np.clip(values, 0, 1)
    rgb = np.where(v > 0.0031308, 1.055 * v ** (1 / 2.4) - 0.055, v * 12.92)
    Image.fromarray(np.rint(255 * rgb[::-1]).astype("uint8")).save(
        file, compress_level=2
    )


def coordinates(sc, part, uv, kind, c):
    st = UsdGeom.PrimvarsAPI(part).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, "f")))
    root = sc.coat(c, kind).GetPath()
    reader = UsdShade.Shader.Define(sc.s, root.AppendChild("reader"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    return reader


def texture(sc, part, uv, kind, c, rough=0.8):
    reader = coordinates(sc, part, uv, kind, c)
    root = sc.coat(c, kind).GetPath()
    src = UsdShade.Shader.Define(sc.s, root.AppendChild("diffuseColor"))
    src.CreateIdAttr("UsdUVTexture")
    src.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    for key in ["S", "T"]:
        src.CreateInput("wrap" + key, Sdf.ValueTypeNames.Token).Set("clamp")
    src.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    finish(sc, c, kind, rough).GetInput("diffuseColor").ConnectToSource(
        src.ConnectableAPI(), "rgb"
    )
    return src.CreateInput("file", Sdf.ValueTypeNames.Asset)


def cold_press(rng, pixels, blank=False):
    w, h = (np.array(SIZE[:2]) * pixels).astype(int)
    noise = rng.standard_normal((h, w), dtype=np.float32)
    pulp = gaussian_filter(noise, [1.1, 2.6])
    base = 1.0 + 0.022 * noise + 0.165 * pulp
    sheet = base[:, :, None] * np.array([0.85, 0.82, 0.743], np.float32)
    if blank:
        return sheet
    # Pre-existing colour tests on the upper part of the reference sheet.
    old = [
        (-101, 79, 16, 21, 42, 0.66),
        (-98, 82, 9, 11, 49, 0.87),
        (-95, 80, 3, 6, 9, 0.62),
        (-86, 62, 8, 3, 43, 0.5),
        (-49, 71, 9, 6, 48, 0.85),
        (-42, 54, 6, 7, 12, 0.44),
        (-24, 74, 10, 6, 17, 0.75),
        (-24, 60, 5, 6, 18, 0.82),
        (-20, 44, 4, 5, 26, 0.63),
        (-16, 28, 8, 7, 16, 0.75),
        (-2, 72, 6, 4, 37, 0.42),
        (5, 50, 5, 9, 3, 0.42),
        (25, 68, 4, 6, 45, 0.51),
        (36, 47, 9, 9, 14, 0.4),
        (42, 28, 6, 5, 8, 0.5),
        (62, 78, 9, 7, 48, 0.9),
        (64, 60, 5, 10, 39, 0.83),
        (90, 83, 11, 6, 43, 0.8),
        (91, 65, 4, 5, 8, 0.75),
        (92, 47, 11, 6, 38, 0.81),
        (69, 40, 9, 10, 19, 0.54),
        (42, 65, 7, 8, 5, 0.61),
        (28, 84, 5, 3, 4, 0.65),
    ]
    for j, (x, y, a, b, v, alpha) in enumerate(old):
        u = int((x + SIZE[0] / 2) * pixels)
        t = int((y + SIZE[1] / 2) * pixels)
        sx = slice(
            max(0, u - int(1.35 * a * pixels)), min(w, u + int(1.35 * a * pixels))
        )
        sy = slice(
            max(0, t - int(1.35 * b * pixels)), min(h, t + int(1.35 * b * pixels))
        )
        yy, xx = np.mgrid[sy, sx]
        dx, dy = (xx - u) / (pixels * a), (yy - t) / (pixels * b)
        theta = np.arctan2(dy, dx)
        r = (
            np.hypot(dx + 0.22 * dy, dy)
            + 0.035 * np.sin(5 * theta + j)
            + 0.03 * np.cos(7 * theta + j)
        )
        r += 0.016 * noise[sy, sx] + 0.065 * pulp[sy, sx]
        rim = np.exp(-(((r - 0.91) / 0.075) ** 2))
        opacity = (
            np.clip(13 * (1.0 - r), 0, 1)
            * alpha
            * (0.84 + 0.16 * np.sin(3 * dx + dy) + 0.26 * pulp[sy, sx])
        )
        if j in (0, 13, 20):
            opacity *= 0.41
        mix = np.clip(opacity + 0.47 * rim, 0, 1)[:, :, None]
        sheet[sy, sx] += mix * (linear(COLOURS[v]) - sheet[sy, sx])
    return sheet


def paper(sc, data, t):
    directory = Path(sc.s.GetRootLayer().realPath).parent
    sc.parent = sc.anchor(sc.m.body("paper").id)
    c = (0.76, 0.72, 0.65)
    sc.box([0, 0, -0.000018], [0.246, 0.210, 0.000684], c, "rubber")
    rng = np.random.default_rng(816)
    pixels = 7
    sheet = cold_press(rng, pixels)
    name = "rag_diffuseColor.png"
    encode(directory / name, sheet)
    # The small paper tile changes only when the solver deposits pigment.
    origin = data["origin"]
    dx = float(data["dx"])
    extent = origin + np.array(data["images"].shape[:0:-1]) * dx
    size = np.array(SIZE[:2]) * M
    low = np.maximum(np.floor((origin + size / 2) * pixels / M).astype(int), 0)
    high = np.minimum(
        np.ceil((extent + size / 2) * pixels / M).astype(int),
        np.array(sheet.shape[1::-1]),
    )
    grid = np.array([[0, 0], low, high, sheet.shape[1::-1]])

    def quad(i, j):
        uv = np.array(
            [
                [grid[i, 0], grid[j, 1]],
                [grid[i + 1, 0], grid[j, 1]],
                [grid[i + 1, 0], grid[j + 1, 1]],
                [grid[i, 0], grid[j + 1, 1]],
            ]
        )
        xyz = np.c_[uv * M / pixels - size / 2, np.full(4, 0.00036)]
        return xyz, uv / grid[-1]

    v, uv = zip(
        *(quad(i, j) for i in range(3) for j in range(3) if (i, j) != (1, 1)),
        strict=True,
    )
    f = np.array([[0, 1, 2], [0, 2, 3]])
    mesh = sc.geo(
        np.vstack(v), np.vstack([f + i * 4 for i in range(8)]), c, "dry", sc.parent
    )
    texture(sc, mesh, np.vstack(uv), "dry", c).Set("./" + name)
    v, _ = quad(1, 1)
    x, y = low
    x1, y1 = high
    base = sheet[y:y1, x:x1].copy()
    iy, ix = np.mgrid[y:y1, x:x1]
    local = (
        (np.stack([ix, iy], axis=-1) + 0.5) * M / pixels - size / 2 - origin
    ) / dx - 0.5
    fibre = rng.standard_normal(base.shape[:2])
    local += rng.standard_normal(local.shape) * 0.1
    grain = np.maximum(0.35, 1.0 + 0.08 * fibre + 0.42 * gaussian_filter(fibre, 1.4))
    hue = np.array(linear(COLOURS[int(data["pan"])]))
    selection = np.searchsorted(data["frames"], t, side="right") - 1
    samples = []
    for i, j in enumerate(selection):
        if samples:
            last = samples[-1][1]
            if last == j or (
                last >= 0 and np.array_equal(data["images"][j], data["images"][last])
            ):
                continue
        samples.append((i, j))
    cols = int(np.ceil(np.sqrt(len(samples))))
    rows = (len(samples) + cols - 1) // cols
    pad = 6
    h, w = base.shape[:2]
    width, height = w + 2 * pad, h + 2 * pad
    atlas = np.zeros((rows * height, cols * width, 3), np.uint8)
    st = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    first = None
    for a, (k, idx) in enumerate(samples):
        if idx < 0:
            image = base
        else:
            pigment = map_coordinates(
                data["images"][idx], local[..., ::-1].transpose(2, 0, 1), order=1
            )
            alpha = 1.0 - np.exp(-3150.0 * pigment * grain)
            image = base + (hue - base) * alpha[..., None]
        # Keep all samples resident. A single atlas avoids asynchronous file swaps.
        r, cx = divmod(a, cols)
        x0, y0 = cx * width, r * height
        im = np.clip(image, 0.0, 1.0)
        im = np.where(im > 0.0031308, 1.055 * im ** (1 / 2.4) - 0.055, im * 12.92)
        atlas[y0 : y0 + height, x0 : x0 + width] = np.pad(
            np.rint(im * 255).astype("uint8"),
            ((pad, pad), (pad, pad), (0, 0)),
            mode="edge",
        )
        coords = (st * [w, h] + [x0 + pad, y0 + pad]) / [cols * width, rows * height]
        mesh = sc.geo(v, f, c, "paint", sc.parent)
        if first is None:
            first = texture(sc, mesh, coords, "paint", c, 0.65)
        else:
            st_attr = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            )
            st_attr.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(coords, "f")))
        visible = mesh.CreateVisibilityAttr()
        visible.Set("invisible")
        visible.Set("invisible", -1)
        visible.Set("inherited", int(k))
        if a + 1 < len(samples):
            visible.Set("invisible", int(samples[a + 1][0]))
    Image.fromarray(atlas[::-1]).save(
        directory / "wash_diffuseColor.png", compress_level=1
    )
    first.Set("./wash_diffuseColor.png")


def detail(sc, c, kind, channel, filename, repeat=False):
    """Attach a linear scalar or tangent-space normal to the existing UVs."""
    root = sc.coat(c, kind).GetPath()
    surface = UsdShade.Shader.Get(sc.s, root.AppendChild("surface"))
    reader = UsdShade.Shader.Get(sc.s, root.AppendChild("reader"))
    tex = UsdShade.Shader.Define(sc.s, root.AppendChild(channel))
    tex.CreateIdAttr("UsdUVTexture")
    ty = Sdf.ValueTypeNames
    tex.CreateInput("st", ty.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    tex.CreateInput("sourceColorSpace", ty.Token).Set("raw")
    tex.CreateInput("file", ty.Asset).Set("./" + filename)
    for axis in "ST":
        tex.CreateInput("wrap" + axis, ty.Token).Set("repeat" if repeat else "clamp")
    if channel == "normal":
        tex.CreateInput("scale", ty.Float4).Set((2, 2, 2, 1))
        tex.CreateInput("bias", ty.Float4).Set((-1, -1, -1, 0))
        surface.CreateInput(channel, ty.Normal3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        surface.GetInput(channel).ConnectToSource(tex.ConnectableAPI(), "r")


def relief(height, scale):
    dy, dx = np.gradient(height)
    p = np.stack((-dx * scale, -dy * scale, np.ones_like(dx)), axis=-1)
    return 0.5 + 0.5 * p / np.linalg.norm(p, axis=-1, keepdims=True)
