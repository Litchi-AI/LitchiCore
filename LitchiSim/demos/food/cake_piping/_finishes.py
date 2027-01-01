"""Deterministic local-space surface maps baked beside the playback stage."""

import numpy as np
from PIL import Image
from pxr import Sdf, UsdGeom, UsdShade

from demos.food.lime_slicing.citrus import bind, material


def field(rng, shape, size=1):
    """Sample variation at a specified grain size in texels."""
    dims = np.maximum(2, np.round(np.divide(shape, size)).astype(int))
    values = rng.standard_normal(dims, dtype=np.float32)
    if tuple(dims) != shape:
        values = np.asarray(Image.fromarray(values).resize(shape[::-1], Image.Resampling.BICUBIC))
    return values


def finish(bar, name, colour, height, roughness, metal=0):
    """Use sRGB colour and unencoded tangent normals and roughness."""
    folder = bar.look.folder

    def save(suffix, data):
        Image.fromarray(np.uint8(np.clip(data, 0, 255))).save(
            folder / (name + suffix + ".png"), compress_level=2
        )

    save("", colour)
    dy, dx = np.gradient(height)
    inv = 127.5 / np.sqrt(1 + dx * dx + dy * dy)
    save("_n", 127.5 + np.stack((-dx * inv, dy * inv, inv), axis=-1))
    save("_r", 255 * roughness)
    mat = material(bar.s, folder, name, 0.5)
    path = mat.GetPath()
    sh = UsdShade.Shader.Get(bar.s, path.AppendChild("surface"))
    tex = UsdShade.Shader.Define(bar.s, path.AppendChild("Roughness"))
    tex.CreateIdAttr("UsdUVTexture")
    ty = Sdf.ValueTypeNames
    tex.CreateInput("file", ty.Asset).Set(Sdf.AssetPath(f"./{folder.name}/{name}_r.png"))
    tex.CreateInput("sourceColorSpace", ty.Token).Set("raw")
    uv = UsdShade.Shader.Get(bar.s, path.AppendChild("texcoord"))
    tex.CreateInput("st", ty.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    sh.GetInput("roughness").ConnectToSource(tex.CreateOutput("r", ty.Float))
    if metal:
        sh.CreateInput("metallic", ty.Float).Set(metal)
    return mat


def bench(bar, slab, surround):
    rng = np.random.default_rng(1113)
    shape = (1440, 2048)
    y, x = np.indices(shape, dtype=np.float32)
    fog = field(rng, shape, 162) + 0.55 * field(rng, shape, 61)
    grit = field(rng, shape)
    fracture = 0.82 * field(rng, shape, 34) + 0.27 * field(rng, shape, 9)
    vein = (x + 1.5 * y + 79 * fog + 23 * fracture + 2 * grit) % 802 - 401
    seam = np.exp(-abs(vein) / 21) + np.exp(-abs(vein) / 4)
    stone = 5.5 * fog + 3 * fracture + 3.4 * grit - 20 * seam
    # Incomplete wiped cup rings on the unused corner of the slab.
    stain = np.exp(-abs(np.hypot(x - 1564, y - 1286) - 89 + grit) / 3)
    stain *= np.clip(0.38 + field(rng, shape, 33), 0, 1)
    marble = finish(bar, "Stone", [165, 166, 157] + (stone - 18 * stain)[..., None],
                    0.035 * grit - 0.023 * seam, 0.39 + 0.038 * fog + 0.03 * grit + 0.18 * stain)
    bind(slab, marble, np.array(slab.GetPointsAttr().Get())[:, :2] / [1.0, 0.71] + 0.5)

    shape = (1536, 2048)
    y, x = np.indices(shape, dtype=np.float32)
    joint = (y // 122).astype(int)
    warp = field(rng, shape, (125, 396))
    fiber = field(rng, shape, (1.8, 58))
    ripple = np.sin(0.25 * y + 8 * warp + 0.82 * field(rng, shape, (14, 116)))
    pores = field(rng, shape, (1, 7))
    value = (rng.uniform(-10, 10, len(y) // 122 + 1)[joint] + 6 * warp
             + 6 * fiber + 6 * ripple + 5 * pores - 32 * (y % 122 < 1.5))
    wood = finish(bar, "Oak", [152, 113, 82] + value[..., None] * [1, 0.91, 0.67],
                  0.043 * pores + 0.065 * fiber + 0.061 * ripple,
                  0.48 + 0.042 * fiber + 0.02 * pores)
    bind(surround, wood, np.array(surround.GetPointsAttr().Get())[:, :2] / [1.8, 1.48] + 0.5)


def wrapped(vertices, faces, axis, length):
    """Keep the seam on one side of each triangle without splitting the mesh."""
    u, v, w = np.roll(vertices, 2 - axis, axis=1).T
    st = np.column_stack((np.arctan2(v, u) / (2 * np.pi) + 0.5, w / length))
    uv = st[faces]
    x = uv[:, :, 0]
    x += (np.ptp(x, axis=1) > 0.5)[:, None] & (x < 0.5)
    return uv


def buttercream(bar):
    """Sparse air pockets and short draw marks in the rotating material frame."""
    rng = np.random.default_rng(189)
    shape = (768, 4096)
    grain = field(rng, shape)
    foam = field(rng, shape, 3.3)
    bubble = np.clip(foam + 0.22 * grain - 1.63, 0, 1.7)
    drag = field(rng, shape, (1.6, 36))
    cloudy = field(rng, shape, 32)
    variation = 1.7 * cloudy + 1.4 * grain + 2.6 * drag - 41 * bubble
    return finish(bar, "Buttercream", [243, 232, 208] + variation[..., None],
                  0.064 * grain + 0.33 * drag + 0.085 * foam - 1.9 * bubble,
                  0.301 + 0.019 * grain + 0.043 * cloudy + 0.028 * drag)


def pouch(bar):
    rng = np.random.default_rng(836)
    shape = (2048, 960)
    y, x = np.indices(shape, dtype=np.float32)
    wrinkle = field(rng, shape, (92, 8))
    line = np.sin(x * 0.43 + 0.019 * y + wrinkle)
    grain = field(rng, shape)
    scuff = field(rng, shape, (11, 4))
    film = 3.5 * wrinkle + 2.1 * grain + 1.8 * scuff + 1.2 * line
    colour = [234, 225, 202] + film[..., None]
    # A printed seam and short unnumbered measuring ticks in the film.
    fold = abs(x - 469)
    print_line = ((fold < 2) | (abs(fold - 8) < 1.5)) & (y > 104) & (y < 1804)
    ticks = (y > 240) & (y < 1730) & (y % 48 < 3) & (x > 478)
    colour[print_line | (ticks & (x < np.where(y % 240 < 5, 527, 507)))] *= [0.32, 0.49, 0.46]
    return finish(bar, "PouchFilm", colour, 0.065 * grain + 0.38 * line + 0.96 * wrinkle,
                  0.31 + 0.032 * scuff + 0.029 * wrinkle)


def tip(bar, mesh, v, f):
    """Rolled stainless steel with circumferential tooling and a polished lip."""
    rng = np.random.default_rng(264)
    shape = (1024, 1024)
    y, x = np.indices(shape, dtype=np.float32)
    turn = field(rng, shape, (1.0, 160))
    grain = field(rng, shape)
    oil = field(rng, shape, 92)
    scratch = np.zeros(shape, dtype=np.float32)
    for _ in range(32):
        u, w = rng.uniform(0, 1024, 2)
        slope = rng.uniform(-0.45, 0.45)
        scratch += np.exp(-abs(y - w + (x - u) * slope) - ((x - u) / 80) ** 2)
    tint = 3.1 * turn + 1.8 * oil - 18 * scratch
    brushed = finish(bar, "Nozzle", [190, 196, 202] + tint[..., None],
                     0.033 * turn + 0.011 * grain - 0.115 * scratch,
                     0.20 + 0.016 * turn + 0.017 * oil + 0.18 * scratch, 0.97)
    bind(mesh, brushed, wrapped(v, f, 0, 0.041) - [0, 2.65])


def platter_metal(bar, mesh):
    """Brushing, wiping and narrow handling marks turn with the disk."""
    rng = np.random.default_rng(993)
    shape = (2048, 2048)
    y, x = np.indices(shape, dtype=np.float32) - 1024
    r = np.hypot(x, y)
    turned = rng.standard_normal(1600)[r.astype(int)]
    grain = field(rng, shape)
    haze = field(rng, shape, 111)
    # Short arcs from a fingertip on the outer metal.
    prints = np.zeros_like(r)
    for a in (0.13, 1.82, 3.76, 5.24):
        dx = x - 954 * np.cos(a)
        dy = y - 954 * np.sin(a)
        dist = np.hypot(dx, 0.68 * dy)
        prints += np.exp(-(dist / 41) ** 2) * (1 + 0.58 * np.cos(1.89 * dist))
    tint = 2.3 * turned + 4.2 * haze + 2.1 * grain
    steel = finish(bar, "Platter", [178, 181, 184] + tint[..., None],
                   0.025 * grain + 0.055 * turned,
                   0.316 + 0.023 * haze + 0.019 * turned + 0.16 * prints, 0.91)
    bind(mesh, steel, np.array(mesh.GetPointsAttr().Get())[:, :2] / 0.341 + 0.5)


def housings(bar, links):
    """Apply a finer finish only to the pale shells on the original links."""
    rng = np.random.default_rng(761)
    shape = (768, 768)
    grain = field(rng, shape)
    use = field(rng, shape, 75)
    value = 1.3 * grain + 1.9 * use
    paint = finish(bar, "Shell", [217, 218, 215] + value[..., None],
                   0.021 * grain, 0.32 + 0.025 * use + 0.026 * grain)
    for link in links.values():
        for prim in link.GetAttr().GetPrim().GetChildren():
            binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding()
            path = binding.GetMaterialPath().AppendChild("surface")
            shader = UsdShade.Shader.Get(bar.s, path)
            if min(shader.GetInput("diffuseColor").Get()) > 0.68:
                mesh = UsdGeom.Mesh(prim)
                v = np.array(mesh.GetPointsAttr().Get())
                axes = np.argsort(np.ptp(v, axis=0))[-2:]
                bind(mesh, paint, v[:, axes] / 0.12 + 0.5)


def linen(bar, mesh):
    rng = np.random.default_rng(1893)
    shape = (704, 1472)
    y, x = np.indices(shape, dtype=np.float32)
    yarn = np.cos(x * 1.51) * np.cos(y * 1.51)
    grain = field(rng, shape)
    weave = 7 * yarn + 8 * grain + 5 * field(rng, shape, 17)
    stripes = ((x % 110 < 42) * 0.51 + (y % 110 < 42) * 0.41)[..., None]
    colour = [202, 184, 160] - [47, 98, 93] * stripes + weave[..., None]
    cloth = finish(bar, "Linen", colour, 0.23 * yarn + 0.18 * grain, 0.84 + 0.04 * grain)
    v = np.array(mesh.GetPointsAttr().Get())
    bind(mesh, cloth, v[:, :2] / [0.33, 0.16] + 0.5)
