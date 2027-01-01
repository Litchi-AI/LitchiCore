"""Bounded, repeatable maps at the scale of the citrus and the work surface."""

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, UsdShade
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree


def noise(rng, shape, dx, dy=None):
    h, w = shape
    grid = rng.standard_normal((round(h / (dy or dx)), round(w / dx)), dtype="f")
    return np.asarray(Image.fromarray(grid).resize((w, h), Image.Resampling.BICUBIC))


def maps(folder, name, color, height, roughness):
    dy, dx = np.gradient(height)
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    normal *= 127.5 / np.linalg.norm(normal, axis=-1, keepdims=True)
    for suffix, values in (("", color), ("_n", normal + 127.5), ("_r", roughness * 255)):
        pixels = np.clip(values, 0, 255).astype(np.uint8)
        Image.fromarray(pixels).save(folder / f"{name}{suffix}.png", compress_level=1)


def finish(look, name, *, metal=0.0, coat=0.0):
    """Attach the linear red channel, not the opaque alpha, as surface roughness."""
    path = "/World/LimeMaterials/" + name
    surface = UsdShade.Shader.Get(look.s, path + "/surface")
    reader = UsdShade.Shader.Get(look.s, path + "/texcoord")
    tex = UsdShade.Shader.Define(look.s, path + "/roughness")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(f"./{look.folder.name}/{name}_r.png")
    )
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    for axis in ("wrapS", "wrapT"):
        tex.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.GetOutput("result"))
    tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
    surface.GetInput("roughness").ConnectToSource(tex.GetOutput("r"))
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    surface.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(coat)


def butcher_block(folder):
    # Seven edge-grain strips on the existing 476 x 358 mm slotted board.
    rng = np.random.default_rng(597)
    w, h = 4096, 3080
    shape = h, w
    y, x = np.ogrid[:h, :w]
    x = x.astype("f") / w
    y = y.astype("f") / h
    stain = noise(rng, shape, 270, 104)
    undulation = noise(rng, shape, 580, 204)
    seam = (y * 7) % 1
    strip = np.floor(y * 7).astype(int)
    slope = rng.uniform(-0.07, 0.07, (7, 1)).astype("f")[strip, 0]
    grain = (y + x * slope + undulation * 0.0029 + stain * 0.00061) * 910
    rings = (0.45 + 0.55 * np.cos(grain + 0.4 * np.sin(2.4 * grain))) ** 5
    fibre = noise(rng, shape, 50, 1.6)
    pore = np.maximum(noise(rng, shape, 9, 1.4) - 1, 0)
    marks = Image.new("L", (w, h))
    pencil = ImageDraw.Draw(marks)
    for i in range(1850):
        a, b = rng.normal((0.45 * w, 0.49 * h), (0.174 * w, 0.141 * h))
        angle = rng.normal(0.24, 0.31) if i % 4 else rng.uniform(-3.14, 3.14)
        length = rng.uniform(26, 270)
        u, v = length * np.sin(angle), length * np.cos(angle)
        pencil.line((a - u, b - v, a + u, b + v), int(rng.uniform(55, 255)), width=1 + i % 2)
    scars = np.asarray(marks, dtype="f") / 255
    scuff = np.exp(-((x - 0.47) / 0.231) ** 2 - ((y - 0.48) / 0.213) ** 2)
    seams = np.exp(-(np.minimum(seam, 1 - seam) / 0.0035) ** 2)
    wear = 1.5 * scuff * np.clip(stain * 0.24 + 0.5, 0, 1)
    shift = np.array([3, -6, 5, -1, 2, -9, 2], dtype="f")[strip]
    detail = 5.6 * fibre + 4 * stain - 11 * rings - 15 * pore - 8 * wear
    light = shift + detail - 20 * seams + 17 * scars + 2.5 * noise(rng, shape, 1)
    color = np.array([162, 116, 80], dtype="f") + light[..., None]
    rough = 0.51 + fibre * 0.035 + 0.07 * scars - 0.182 * wear + 0.045 * undulation
    relief = 0.026 * fibre - 0.05 * rings - 0.22 * scars - 0.098 * pore - 0.32 * seams
    maps(folder, "board", color, relief, rough)


def flavedo(folder):
    # The original UVs span a 207 mm circumference and 86 mm from pole to pole.
    rng = np.random.default_rng(4619)
    w, h = 4096, 1696
    shape = h, w
    mask = np.ones(shape, dtype=bool)
    mask[rng.integers(h, size=13400), rng.integers(w, size=13400)] = False
    d = distance_transform_edt(np.pad(mask, ((0, 0), (48, 48)), mode="wrap"))
    d = d[:, 48:-48].astype("f") / np.maximum(3.6, 5.2 + 1.1 * noise(rng, shape, 31))
    gland = np.exp(-d * d)
    rim = np.exp(-7 * (d - 1.36) ** 2)
    cloud = noise(rng, shape, 310) + 0.42 * noise(rng, shape, 71)
    grain = noise(rng, shape, 3.8)
    tone = np.clip(0.40 + cloud * 0.155 + grain * 0.04, 0, 1)
    color = np.array([37, 96, 13], "f") + tone[..., None] * np.array([106, 77, 24], "f")
    color += (4 * grain - 37 * gland + 22 * rim)[..., None]
    relief = 0.31 * grain - 2.05 * gland + 0.51 * rim + 0.46 * noise(rng, shape, 13)
    rough = 0.245 + grain * 0.036 - 0.04 * rim + 0.05 * gland + 0.031 * cloud
    maps(folder, "zest", color, relief, rough)


def sections(folder):
    """Keep the shared cross section and add twelve curved, depth-indexed side maps."""
    rng = np.random.default_rng(9863)
    shape = (512, 2048)
    tuft = noise(rng, shape, 4, 7)
    grain = noise(rng, shape, 1.25)
    fibre = noise(rng, shape, 1.5, 6)
    tear = noise(rng, shape, 19, 33) + 0.5 * noise(rng, shape, 7)
    y, x = np.indices(shape, dtype="f")
    # Tangential cuts expose long wet vesicles between the radial membranes.
    points = rng.random((4650, 2)) * [2048, 177]
    samples = np.stack([x + 3 * tear, y * 0.345 + tuft * 0.65], axis=-1)
    dist, nearest = cKDTree(points).query(samples, k=2)
    sacs = np.clip((dist[..., 1] - dist[..., 0]) / 2.4, 0, 1).astype("f")
    shade = rng.standard_normal(len(points), dtype="f")[nearest[..., 0]]
    a = (x - 32.768) * (2 * np.pi / (0.968 * 2048)) - np.pi
    spoke = 9 * (a + 0.045 * np.sin(3 * a + 0.9) + 0.015 * np.cos(5 * a - 1.5)
                 + 0.012 + 0.002 * tear)
    membrane = np.exp(-190 * np.sin(spoke / 2) ** 2)

    # Use the same pore locations in adjacent layers. The colour change across
    # layers follows measured distance from the ellipsoidal skin.
    color = Image.open(folder / "pulp.png")
    normal = Image.open(folder / "pulp_n.png")
    base = np.asarray(color, dtype="f")
    juice = np.clip((222 - base[..., 2]) / 95, 0, 1)
    base -= juice[..., None] * np.array([20, 6, 21], "f")
    atlases = [Image.new("RGB", (4096, 4096), (223, 225, 173)),
               Image.new("RGB", (4096, 4096), (128, 128, 255)),
               Image.new("L", (4096, 4096), 100)]
    atlases[0].paste(Image.fromarray(np.clip(base, 0, 255).astype("B")))
    atlases[1].paste(normal)
    atlases[2].paste(Image.fromarray((113 - 77 * juice).astype("B")))
    for layer in range(12):
        depth = (layer + 0.5) * 0.75
        green = np.clip((1.22 - depth) * 1.05 + 0.085 * tear, 0, 1)
        if layer == 0:
            # Continuous shoulder from green rind to pith, sampled by depth.
            green = np.clip((1.2 - (y - 8) * (3.6 / 496)) * 1.8 + 0.06 * tear, 0, 1)
        wet = np.clip((depth - 4.86) / 2.6 + 0.125 * tear, 0, 1) * (1 - 0.9 * membrane)
        pith = np.array([229, 229, 192], "f") + (6 * tuft + 10 * grain + 6 * fibre)[..., None]
        flesh = np.array([180, 199, 85], "f") + (34 * (1 - sacs) + 5 * grain + 6 * tear + 9 * shade)[..., None]
        albedo = pith + (flesh - pith) * wet[..., None]
        albedo += (np.array([65, 123, 18], "f") - albedo) * green[..., None]
        relief = 0.095 * grain + 0.20 * tuft + 0.085 * fibre + 1.34 * sacs * wet
        dy, dx = np.gradient(relief)
        n = np.stack([-dx, dy, np.ones_like(dx)], axis=-1)
        n *= 127.5 / np.linalg.norm(n, axis=-1, keepdims=True)
        roughness = (0.49 - 0.365 * wet - 0.14 * green + 0.055 * fibre) * 255
        xy = ((layer % 2) * 2048, 1024 + (layer // 2) * 512)
        for atlas, data in zip(atlases, (albedo, n + 127.5, roughness)):
            atlas.paste(Image.fromarray(np.clip(data, 0, 255).astype("B")), xy)
    for atlas, suffix in zip(atlases, ("", "_n", "_r")):
        atlas.save(folder / f"pulp{suffix}.png", compress_level=1)


def grind(folder):
    rng = np.random.default_rng(535)
    shape = (704, 2048)
    grain = noise(rng, shape, 98, 1)
    streak = noise(rng, shape, 540, 8)
    wipe = noise(rng, shape, 137, 53)
    y, x = np.mgrid[-1:1:704j, -1:1:2048j].astype("f")
    # Weak fingerprint residue near the heel, in blade-local coordinates.
    r = np.hypot((x - 0.71) * 2.5, y + 0.35 + 0.028 * wipe)
    print_oil = np.exp(-7 * r * r) * (0.5 + 0.5 * np.cos(515 * r))
    tone = 5 * grain + 3.5 * streak + 2 * wipe
    relief = 0.042 * grain + 0.017 * streak + 0.038 * print_oil
    rough = 0.30 + 0.034 * grain + 0.023 * streak + 0.025 * wipe + 0.14 * print_oil
    for name, rgb, factor in (("steel", [191, 198, 202], 1), ("honed", [235, 236, 237], 0.6)):
        maps(folder, name, np.asarray(rgb, "f") + tone[..., None], relief * factor, rough * factor)


def stone(folder):
    rng = np.random.default_rng(518)
    shape = (1536, 1536)
    grain = noise(rng, shape, 1.2)
    cloud = noise(rng, shape, 110) + 0.53 * noise(rng, shape, 30)
    silica = np.clip(grain - 0.8, 0, 1)
    value = 8 * grain + 6 * cloud + 23 * silica
    color = np.asarray([144, 144, 137], "f") + value[..., None]
    maps(folder, "quartz", color, 0.07 * grain, 0.43 + 0.04 * cloud - 0.12 * silica)


def housings(folder):
    rng = np.random.default_rng(693)
    shape = (1024, 1024)
    rub = noise(rng, shape, 177, 70)
    stipple = noise(rng, shape, 1.4)
    scuff = np.maximum(0.0, noise(rng, shape, 49, 1.2) - 2.2)
    for name, rgb, rough, relief in (
        ("shell", [216, 214, 206], 0.38, 0.021),
        ("pad", [43, 50, 55], 0.61, 0.105),
    ):
        tone = 2.2 * stipple + 11 * scuff + 2.1 * rub
        color = np.asarray(rgb, "f") + tone[..., None]
        maps(folder, name, color, relief * stipple - 0.17 * scuff,
             rough - 0.04 * rub + 0.035 * stipple + 0.11 * scuff)
