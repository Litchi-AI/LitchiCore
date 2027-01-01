"""Render-only writing desk around the stamp set: procedural wood, paper, cloth, furniture and window light.

Every texture is baked here in real units. Nothing in this file is simulated.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pxr import Sdf, UsdLux, UsdShade
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from scipy.spatial.transform import Rotation

from litchisim.render.finish import encoded, linear, save_map
from litchisim.render.ovrtx.film import area_light, new_stage, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import lathe, merge, rounded_box, smoothstep, tube, unit
from litchisim.render.ovrtx.usd import set_mdl_surface

DESK = (2.42, 1.53)
WALL, LEFT, RIGHT, FLOOR = 0.80, -1.36, 2.30, -0.74
DAY, WARM = (1.0, 0.97, 0.92), (1.0, 0.74, 0.46)

# Light and dark sRGB tones, ring spacing in metres.
WOODS = dict(
    pear=((202, 156, 122), (140, 92, 64), 0.0024),
    beech=((224, 190, 146), (176, 128, 84), 0.0023),
    maple=((232, 208, 170), (196, 156, 112), 0.0031),
    walnut=((134, 96, 68), (74, 48, 34), 0.0034),
    oak=((180, 145, 109), (142, 107, 75), 0.0025),
)


# ---------------------------------------------------------------- textures


def blotches(shape, sigma, rng):
    """Tiling unit-variance noise; broad features are filtered on a coarser grid."""
    sigma = np.broadcast_to(sigma, 2)
    small = [int(np.ceil(n / max(1, k // 5))) for n, k in zip(shape, sigma)]
    a = gaussian_filter(rng.normal(size=small).astype("f"), sigma * small / shape, mode="wrap")
    if small != list(shape):
        a = zoom(a, np.divide(shape, small), order=1, mode="grid-wrap", grid_mode=True)
    return a / a.std()


def normals(height, pitch):
    """Tangent normals, 0..1, of a tiling height field in metres whose rows run up."""
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * pitch)
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * pitch)
    return (128 + 127 * unit(np.dstack([-gx, -gy, np.ones_like(gx)]))) / 255


def store(folder, name, **maps):
    """Save maps whose rows run up; returns their paths by kind."""
    return {k: save_map(folder / f"{name}_{k}.png", a[::-1]) for k, a in maps.items()}


def textured(stage, name, maps, **inputs):
    """OmniSurface over baked maps: colour, normal and roughness."""
    slots = dict(
        color="diffuse_reflection_color_image",
        normal="geometry_normal_image",
        rough="specular_reflection_roughness_image",
    )
    look = dict(diffuse_reflection_weight=1.0, specular_reflection_weight=0.6)
    look |= {slots[k]: path for k, path in maps.items()}
    return omni_surface(stage, f"/World/Looks/{name}", **look | inputs)


class Noise:
    """Smooth periodic noise through space; ``period`` makes it repeat after that length along the last axis."""

    def __init__(self, seed, period=None):
        self.period = period
        rng = np.random.default_rng(seed)
        self.grid = rng.normal(size=(48, 48, 48)).astype("f")
        self.years = rng.uniform(0.45, 1.0, 512).astype("f")

    def smooth(self, p, cell, step=8):
        """Cubic noise over an image of points whose ``cell`` spans many pixels."""
        axes = [np.unique(np.r_[np.arange(0, n, step), n - 1]) for n in p.shape[:2]]
        a = self(p[np.ix_(*axes)], cell, 3)
        for k, n in enumerate(p.shape[:2]):
            i = np.clip(np.searchsorted(axes[k], np.arange(n), "right") - 1, 0, len(axes[k]) - 2)
            f = ((np.arange(n) - axes[k][i]) / (axes[k][i + 1] - axes[k][i])).astype("f")
            a = np.moveaxis(a, k, -1)
            a = np.moveaxis(a[..., i] * (1 - f) + a[..., i + 1] * f, -1, k)
        return a

    def __call__(self, p, cell, order=1):
        cell, grid = np.array(cell, "f"), self.grid
        if self.period:
            count = self.period / cell[2]
            count = max(2, round(count)) if count <= 48 else 48 * round(count / 48)
            cell[2], grid = self.period / count, grid[:, :, :count]
        sample = lambda q: map_coordinates(grid, np.moveaxis(q / cell, -1, 0), order=order, mode="grid-wrap", prefilter=False)
        with ThreadPoolExecutor() as pool:
            return np.concatenate(list(pool.map(sample, np.array_split(p, max(1, len(p) // 128)))))


def wood(p, noise, pith, spacing):
    """Tone (0 light, 1 dark) and height of solid wood at points ``p``, grain along the last axis.

    Rings, vessels and rays are functions of the position in the plank, so end grain and long
    grain meet at every edge.
    """
    bend = np.stack([noise.smooth(p + 0.31 * k, (0.021, 0.021, 0.110)) for k in range(2)], -1)
    q = p[..., :2] - np.asarray(pith, "f") + 0.0042 * bend
    radius = np.linalg.norm(q, axis=-1)
    ring = radius / spacing + 0.55 * noise.smooth(p + 0.77, (0.011, 0.011, 0.190))
    age, year = ring % 1.0, np.floor(ring).astype(int) % 512
    late = smoothstep((age - 0.35) / 0.55) * (1 - smoothstep((age - 0.93) / 0.07)) * noise.years[year]
    fibre = noise(p, (0.00013, 0.00013, 0.0070))
    vessel = smoothstep((noise(p + 0.13, (0.00019, 0.00019, 0.0110)) - 0.75) / 0.8)
    around = np.arctan2(q[..., 1], q[..., 0]) * np.linalg.norm(pith)
    ray = smoothstep((noise(np.stack([around, radius, p[..., 2]], -1), (0.00026, 0.0050, 0.0016)) - 0.9) / 0.8)
    cloud = noise.smooth(p + 0.5, (0.016, 0.016, 0.075))
    tone = 0.20 + 0.62 * late + 0.07 * fibre + 0.20 * vessel - 0.10 * ray + 0.16 * cloud
    return tone, 1e-6 * (5.0 * late + 3.0 * fibre - 13.0 * vessel)


def tint(tone, light, dark):
    light, dark = linear(np.array(light) / 255), linear(np.array(dark) / 255)
    return light * (dark / light) ** np.clip(tone, -0.25, 1.5)[..., None]


class Design:
    """Inked ellipses on the top of a block, in metres."""

    def __init__(self):
        self.marks = []

    def mark(self, x, y, a, b, angle, color):
        self.marks.append((x, y, a, b, angle, color))

    def print(self, x, y, color, grip):
        """Lay the marks over linear ``color``; ``grip`` is how well the wood takes ink."""
        for cx, cy, a, b, angle, ink in self.marks:
            c, s = np.cos(angle), np.sin(angle)
            u, v = c * (x - cx) + s * (y - cy), c * (y - cy) - s * (x - cx)
            inside = (1 - np.hypot(u / a, v / b)) * min(a, b)
            cover = (0.90 * smoothstep(inside / 0.00030 + 0.5) * np.clip(grip, 0, 1))[..., None]
            color = color * (1 - cover) + cover * np.asarray(ink)
        return color


def timber(stage, folder, path, dims, species, seed, *, along=2, px=11000, design=None, radius=0.0009, shade=1.0):
    """A block of solid wood centred on its own origin, with all six faces cut from one piece."""
    light, dark, spacing = WOODS[species]
    rng = np.random.default_rng(seed)
    noise = Noise(seed)
    dims = np.asarray(dims, float)
    across = [k for k in range(3) if k != along]
    span = dims[across].max()
    turn = rng.uniform(0, 2 * np.pi)
    pith = (0.45 * span + rng.uniform(0.004, 0.022)) * np.array([np.cos(turn), np.sin(turn)])
    shift = rng.uniform(0, 1, 3)
    order = np.sort(dims)
    width, height = int(order[2] * px), int(order[1] * px)
    maps = [np.zeros((3 * height, 2 * width) + c, "f") for c in ((3,), (3,), ())]
    solid = rounded_box(dims, radius=min(radius, 0.2 * dims.min()), steps=3)
    corners = solid.v.reshape(6, -1, 3)
    uv = []
    for face in range(6):
        axis, sign = face // 2, face % 2 * 2 - 1
        a, b = sorted((k for k in range(3) if k != axis), key=lambda k: -dims[k])
        ga = (np.arange(width) + 0.5) / width - 0.5
        gb = (np.arange(height) + 0.5) / height - 0.5
        size = np.array([order[2], order[1]])
        p = np.empty((height, width, 3), "f")
        p[..., axis] = sign * dims[axis] / 2
        p[..., a], p[..., b] = np.meshgrid(ga * size[0], gb * size[1])
        tone, relief = wood(p[..., [*across, along]] + shift * [0, 0, 1], noise, pith, spacing)
        rim = np.minimum(dims[a] / 2 - abs(p[..., a]), dims[b] / 2 - abs(p[..., b]))
        grime = np.exp(-np.maximum(rim, 0) / 0.0008) * (0.6 + 0.4 * noise.smooth(p, (0.004,) * 3))
        end = axis == along
        color = shade * tint(tone + 0.20 * end + 0.22 * grime, light, dark)
        if design and face == 5:
            color = design.print(p[..., 0], p[..., 1], color, 1.05 - 0.45 * tone)
        rough = 0.46 + 0.16 * end + 0.07 * noise.smooth(p + 0.2, (0.007,) * 3) + 0.10 * tone
        cell = np.s_[face // 2 * height : (face // 2 + 1) * height, face % 2 * width : (face % 2 + 1) * width]
        for image, value in zip(maps, (encoded(color), normals(relief * (1.6 if end else 1.0), 1 / px), rough)):
            image[cell] = value
        uv.append((corners[face][:, [a, b]] / size + 0.5 + [face % 2, face // 2]) / [2, 3])
    name = path.rsplit("/", 1)[-1]
    look = textured(stage, name, store(folder, name, color=maps[0], normal=maps[1], rough=maps[2]))
    return write_mesh(stage, path, solid.v, solid.f, solid.n, np.concatenate(uv), look)


def boards(folder, species, seed, *, n=4096, length=1.21, row=0.17, rows=3):
    """Flat-sawn boards side by side in one tile, grain along u; the tile is ``length`` by ``rows * row``."""
    light, dark, spacing = WOODS[species]
    rng = np.random.default_rng(seed)
    x = (np.arange(n, dtype="f") + 0.5) / n * length
    m = n // rows
    tones, reliefs = [], []
    for k in range(rows):
        y = (np.arange(m, dtype="f") + 0.5) / m * row - row / 2
        wave = 2 * np.pi * x / length
        noise = Noise(seed + 7 * k, length)
        # The pith wanders under the board, which closes the rings into cathedrals.
        depth = 0.058 + 0.010 * np.sin(wave + rng.uniform(0, 6)) + 0.003 * np.sin(2 * wave + rng.uniform(0, 6))
        side = rng.uniform(-0.03, 0.03) + 0.012 * np.sin(wave + rng.uniform(0, 6))
        p = np.empty((m, n, 3), "f")
        p[..., 0] = y[:, None] - side
        p[..., 1] = depth
        p[..., 2] = x
        tone, relief = wood(p, noise, (0.0, 0.0001), spacing)
        gap = np.exp(-(((row / 2 - abs(y)) / 0.00045) ** 2))[:, None]
        # A sanded and oiled top shows less contrast between the rings than a freshly cut block.
        tones.append(0.32 + 0.68 * (tone - 0.32) + rng.uniform(-0.12, 0.16) + 1.1 * gap)
        reliefs.append(0.5 * relief - 2.2e-4 * gap)
    tone, relief = np.vstack(tones), np.vstack(reliefs)
    shape = tone.shape
    wiped = blotches(shape, (14, 240), rng)
    lines = scratches(shape, 130, rng, (60, 620))
    tone = tone + 0.045 * wiped - 0.22 * lines
    rough = 0.47 + 0.045 * wiped + 0.05 * blotches(shape, (60, 50), rng) + 0.22 * lines + 0.08 * tone
    slope = normals(relief * 0.8 - 6e-6 * lines, length / n)
    return store(folder, species + "_boards", color=encoded(tint(tone, light, dark)), normal=slope, rough=rough)


def scratches(shape, count, rng, length):
    """Hairlines, 0..1, of a random length range in pixels."""
    h, w = shape
    sheet = Image.new("L", (w, h))
    pen = ImageDraw.Draw(sheet)
    for _ in range(count):
        start, angle, half = rng.uniform(0, (w, h)), rng.uniform(0, np.pi), 0.5 * rng.uniform(*length)
        bent = angle + rng.uniform(-0.15, 0.15)
        middle = start + half * np.array([np.cos(angle), np.sin(angle)])
        end = middle + half * np.array([np.cos(bent), np.sin(bent)])
        pen.line([*start, *middle, *end], fill=int(rng.uniform(50, 190)))
    return np.asarray(sheet.filter(ImageFilter.GaussianBlur(0.6)), "f") / 255


def fibres(n, px, seed=5):
    """A tile of cotton paper: linear-looking sRGB colour and height (metres), rows up, ``px`` pixels per metre."""
    rng = np.random.default_rng(seed)
    big = Image.new("L", (n, n), 128)
    pen = ImageDraw.Draw(big)
    for length, wide, faint, density in ((0.0022, 1, 60, 7e5), (0.0065, 3, 34, 7e4), (0.0140, 4, 74, 2.2e4)):
        for _ in range(int(density * (n / px) ** 2)):
            heading = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.normal(0, 0.20, 12))
            path = np.cumsum(np.c_[np.cos(heading), np.sin(heading)], 0) * rng.uniform(0.4, 1.3) * length * px / 12
            path += rng.uniform(0, n, 2)
            fill = int(128 + rng.choice([-1, 1], p=[0.35, 0.65]) * rng.uniform(0.3, 1) * faint)
            for move in ((0, 0), (n, 0), (-n, 0), (0, n), (0, -n)):
                pen.line([tuple(q) for q in path + move], fill=fill, width=wide)
    strand = gaussian_filter(np.asarray(big, "f") / 128 - 1, 0.8, mode="wrap")
    tooth = blotches((n, n), 1.1, rng)
    felt = blotches((n, n), 5.0, rng)
    tone = 0.905 + 0.115 * strand + 0.006 * tooth + 0.008 * felt + 0.003 * blotches((n, n), 0.0035 * px, rng)
    color = tone[..., None] * np.array([1.0, 0.978, 0.925], "f")
    return color, 1e-6 * (34 * strand + 3.0 * tooth + 9.0 * felt)


def cloth(folder, size, threads=100, n=2048):
    """The ink-soaked cover of a stamp pad ``size`` metres wide: woven cotton, pressed flat and wet in places."""
    rng = np.random.default_rng(23)
    warp = 0.10 * np.stack([blotches((n, n), 40, rng) for _ in range(2)])
    y, x = (np.mgrid[:n, :n].astype("f") + 0.5) / n * threads + warp
    ix, iy = np.floor(x), np.floor(y)

    def yarn(across, along, index):
        bow = np.sqrt(np.clip(1 - (2 * (across % 1) - 1) ** 2, 0, 1))
        return bow * (0.62 + 0.38 * np.cos(np.pi * (along + index - 0.5)))

    weave = np.maximum(yarn(x, y, ix), yarn(y, x, iy + 1))
    fuzz = blotches((n, n), (0.8, 2.0), rng) + blotches((n, n), (2.0, 0.8), rng)
    flat = np.zeros((n, n), "f")
    for cx, cy, r in ((0.40, 0.44, 0.20), (0.63, 0.58, 0.17), (0.49, 0.72, 0.12)):
        flat += np.exp(-(((x / threads - cx) ** 2 + (y / threads - cy) ** 2) / r**2) ** 2)
    flat = np.clip(flat + 0.12 * blotches((n, n), 60, rng), 0, 1)
    pool = smoothstep(0.5 + 0.35 * blotches((n, n), 34, rng) + 0.5 * flat - 0.25)
    tone = (0.34 + 0.66 * weave) * (1 + 0.05 * fuzz) * (1 - 0.16 * flat)
    color = np.clip(tone, 0, 1.2)[..., None] * linear(np.array([222, 34, 38]) / 255)
    color += 0.012 * np.clip(fuzz, 0, 3)[..., None]
    rough = 0.52 - 0.26 * pool + 0.05 * fuzz - 0.06 * weave
    height = size / threads * (0.24 * weave * (1 - 0.45 * flat)) + 2.5e-6 * fuzz
    return store(folder, "cloth", color=encoded(color), normal=normals(height, size / n), rough=rough)


def plaster(folder, n=2048, size=1.1):
    rng = np.random.default_rng(31)
    trowel = blotches((n, n), (9, 70), rng) + blotches((n, n), (60, 14), rng)
    sand = blotches((n, n), 1.4, rng)
    height = 1.1e-4 * trowel + 1.6e-5 * sand
    tone = 0.93 + 0.012 * trowel + 0.010 * sand + 0.022 * blotches((n, n), 170, rng)
    return store(folder, "plaster", color=np.repeat(tone[..., None], 3, 2), normal=normals(height, size / n))


def linen(folder, n=1024, threads=96):
    rng = np.random.default_rng(41)
    y, x = (np.mgrid[:n, :n].astype("f") + 0.5) / n * threads
    weave = np.where((np.floor(x) + np.floor(y)) % 2, abs(np.sin(np.pi * x)), abs(np.sin(np.pi * y)))
    height = 6e-5 * weave * (1 + 0.25 * blotches((n, n), (2, 40), rng))
    return store(folder, "linen", normal=normals(height, 0.05 / n))["normal"]


def pages(folder, n=1024):
    """Paper edges of a book, leaves along u."""
    rng = np.random.default_rng(43)
    leaf = blotches((n, n), (0.8, 200), rng)
    tone = np.clip(0.80 + 0.055 * leaf + 0.03 * blotches((n, n), 60, rng), 0, 1)
    color = tone[..., None] * np.array([1.0, 0.95, 0.84])
    return store(folder, "pages", color=color, normal=normals(3e-5 * leaf, 0.06 / n))


def handled(folder, n=2048):
    """Tiling colour and roughness of used robot paint: hand grease, dust and hairlines."""
    rng = np.random.default_rng(3)
    grease = np.clip(0.6 * blotches((n, n), 60, rng) + 0.5 * blotches((n, n), 18, rng), -2, 2)
    lines = scratches((n, n), 90, rng, (20, 330))
    rough = 0.36 + 0.075 * grease + 0.015 * blotches((n, n), 1, rng) + 0.18 * lines
    tone = 1 - 0.022 * np.clip(blotches((n, n), 40, rng), 0, 3) - 0.13 * lines
    maps = store(folder, "handled", color=tone[..., None] * np.array([1, 0.995, 0.985]), rough=rough)
    return maps["color"], maps["rough"]


def wear(stage, folder):
    """Give the plain painted coats of the robot the marks of use, projected in each link's own frame."""
    color, rough = handled(folder)
    worn = {}
    for prim in list(stage.Traverse()):
        path = prim.GetPath()
        if prim.GetTypeName() != "Material" or not path.name.startswith("coat"):
            continue
        shader = UsdShade.Shader(prim.GetChild("surface"))
        paint = np.array(shader.GetInput("diffuseColor").Get())
        bright = paint.min() > 0.6
        look = UsdShade.Material.Define(stage, f"/World/Looks/worn_{path.name}")
        node = f"{look.GetPath()}/Surface"
        inputs = dict(
            diffuse_texture=color,
            diffuse_tint=paint * [0.86, 0.865, 0.87] if bright else paint,
            reflectionroughness_texture=rough,
            reflection_roughness_texture_influence=0.85,
            reflection_roughness_constant=float(shader.GetInput("roughness").Get()),
            metallic_constant=float(shader.GetInput("metallic").Get()),
            project_uvw=True,
            world_or_object=False,
            texture_scale=(5.0, 5.0),
        )
        set_mdl_surface(look, node, "OmniPBR.mdl", "OmniPBR", inputs)
        UsdShade.Shader.Get(stage, node).GetInput("diffuse_texture").GetAttr().SetColorSpace("sRGB")
        worn[path] = look
    for prim in stage.Traverse():
        if prim.GetTypeName() == "Mesh":
            bound = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
            if bound in worn:
                UsdShade.MaterialBindingAPI(prim).Bind(worn[bound])


# ---------------------------------------------------------------- the room


class Study:
    """Solids by finish, under /World/Study."""

    def __init__(self, stage, folder):
        self.stage, self.count, self.looks = stage, 0, {}
        wall, weave, edge = plaster(folder), linen(folder), pages(folder)
        self.looks["desk"] = textured(stage, "desk", boards(folder, "oak", 11)), (1.21, 0.51)
        self.looks["pages"] = textured(stage, "pages", edge, specular_reflection_roughness=0.9), 0.06
        self.looks["shelf"] = textured(stage, "shelf", boards(folder, "walnut", 29, n=2048)), (1.21, 0.51)
        self.painted("plaster", (0.60, 0.585, 0.53), wall["normal"], 1.1, 0.8)
        self.painted("sage", (0.215, 0.262, 0.225), wall["normal"], 1.1, 0.42)
        self.painted("white", (0.72, 0.70, 0.65), wall["normal"], 1.1, 0.35)
        self.painted("floor", (0.13, 0.095, 0.070), wall["normal"], 1.1, 0.5)
        for name, color in dict(
            navy=(0.030, 0.052, 0.095), ochre=(0.42, 0.25, 0.075), moss=(0.085, 0.115, 0.060),
            bone=(0.56, 0.50, 0.40), clay=(0.27, 0.115, 0.070), slate=(0.13, 0.155, 0.17),
        ).items():
            self.painted(name, color, weave, 0.05, 0.75)
        self.plain("brass", (0.72, 0.50, 0.24), 0.30, metalness=1.0)
        self.plain("enamel", (0.040, 0.095, 0.075), 0.16)
        self.plain("glaze", (0.47, 0.55, 0.55), 0.14)
        self.plain("stoneware", (0.50, 0.44, 0.35), 0.42)
        self.plain("ink", (0.012, 0.013, 0.018), 0.08)
        self.plain("rubber", (0.022, 0.022, 0.023), 0.5)
        self.plain("bristle", (0.105, 0.070, 0.045), 0.7)
        self.plain("tan", (0.50, 0.31, 0.16), 0.40)
        self.plain("yellow", (0.62, 0.36, 0.035), 0.32)
        self.plain("card", (0.62, 0.57, 0.47), 0.8)
        for name, power, color in (("bulb", 9000.0, WARM), ("sky", 5200.0, (0.86, 0.93, 1.0))):
            look = omni_surface(stage, f"/World/Looks/{name}", diffuse_reflection_weight=0.0,
                                specular_reflection_weight=0.0, emission_weight=1.0, emission_intensity=power,
                                emission_color=color)
            self.looks[name] = look, 1.0

    def painted(self, name, color, normal, tile, rough):
        self.plain(name, color, rough, tile=tile, geometry_normal_image=normal)

    def plain(self, name, color, rough, *, tile=1.0, **more):
        look = dict(diffuse_reflection_weight=1.0, diffuse_reflection_color=color,
                    specular_reflection_weight=0.8, specular_reflection_roughness=rough)
        self.looks[name] = omni_surface(self.stage, f"/World/Looks/{name}", **look | more), tile

    def add(self, finish, *parts, at=(0.0, 0.0, 0.0), turn=(0.0, 0.0, 0.0)):
        look, tile = self.looks[finish]
        turn = turn if isinstance(turn, Rotation) else Rotation.from_euler("xyz", turn, degrees=True)
        solid = merge(parts).moved(at, turn.as_matrix())
        self.count += 1
        return write_mesh(self.stage, f"/World/Study/{finish}_{self.count}", *solid, look, tile=tile)

    def book(self, size, cover, *, at, turn=(0.0, 0.0, 0.0), bands=2):
        """Thickness, depth and height of a book standing on z = 0, spine towards -y."""
        t, d, h = size
        boards_ = [rounded_box((0.0026, d, h), (s * (t / 2 - 0.0013), 0, h / 2), 0.0008) for s in (-1, 1)]
        spine = rounded_box((t, 0.0040, h), (0, -d / 2, h / 2), 0.0019, 3)
        self.add(cover, *boards_, spine, at=at, turn=turn)
        self.add("pages", rounded_box((t - 0.0054, d - 0.010, h - 0.008), (0, 0, h / 2), 0.0005), at=at, turn=turn)
        bars = [rounded_box((t - 0.004, 0.0004, 0.0022), (0, -d / 2 - 0.0020, z * h), 0.0001)
                for z in (0.80, 0.86, 0.16)[:bands]]
        if bars:
            self.add("brass", *bars, at=at, turn=turn)


def furnish(stage, folder):
    """The desk, the walls and what a printmaker leaves standing at the back of the desk."""
    study = Study(stage, folder)
    room(study)
    clutter(study)
    return study


def room(study):
    w, d = DESK
    rows = np.arange(-4, 5) * 0.17
    for k, y in enumerate(rows):
        top = rounded_box((w, 0.1699, 0.034), (0, y, -0.017), 0.0008)
        shift = np.array([0.37 * k % 1.21, (k % 3 - 1) * 0.17 + 0.255 - y])
        flip = np.array([-1.0 if k % 2 else 1.0, 1.0])
        uv = (top.v[:, :2] * flip + shift).copy()
        study.add("desk", top._replace(uv=uv))
    study.add("desk", rounded_box((w - 0.10, 0.03, 0.10), (0, -d / 2 + 0.07, -0.085)))
    long, deep = RIGHT - LEFT, 3.6
    middle = (LEFT + RIGHT) / 2
    study.add("floor", rounded_box((long, deep, 0.04), (middle, WALL - deep / 2, FLOOR - 0.02)))
    study.add("plaster", rounded_box((long + 0.2, 0.10, 2.0), (middle, WALL + 0.066, 1.28)))
    study.add("plaster", rounded_box((0.10, deep, 2.9), (RIGHT + 0.05, WALL - deep / 2, 0.70)))
    # Boarded dado with a rail, a hand's width of plaster showing above it.
    dado = [rounded_box((0.0885, 0.016, 1.02), (x, WALL + 0.012, -0.23), 0.0022, 3)
            for x in np.arange(LEFT, RIGHT, 0.0895)]
    study.add("sage", *dado, rounded_box((long, 0.034, 0.030), (middle, WALL - 0.003, 0.292), 0.006, 3),
              rounded_box((long, 0.020, 0.052), (middle, WALL + 0.004, 0.258), 0.003))
    # The window wall: a casement on the left throws the light across the desk.
    y0, y1, z0, z1 = -0.62, 0.62, 0.16, 1.45
    x = LEFT - 0.05
    front = WALL - deep
    study.add("plaster",
              rounded_box((0.10, WALL - y1, 2.9), (x, (WALL + y1) / 2, 0.70)),
              rounded_box((0.10, y0 - front, 2.9), (x, (front + y0) / 2, 0.70)),
              rounded_box((0.10, y1 - y0, z0 - FLOOR), (x, (y0 + y1) / 2, (FLOOR + z0) / 2)),
              rounded_box((0.10, y1 - y0, 2.15 - z1), (x, (y0 + y1) / 2, (z1 + 2.15) / 2)))
    bars = [rounded_box((0.045, 0.045, z1 - z0), (LEFT - 0.03, y, (z0 + z1) / 2), 0.004) for y in (y0, 0.0, y1)]
    bars += [rounded_box((0.045, y1 - y0, 0.045), (LEFT - 0.03, 0, z), 0.004) for z in (z0, z1)]
    bars += [rounded_box((0.026, y1 - y0, 0.022), (LEFT - 0.03, 0, z), 0.004) for z in (0.59, 1.02)]
    study.add("white", *bars, rounded_box((0.16, y1 - y0 + 0.12, 0.026), (LEFT + 0.03, 0, z0 - 0.03), 0.005))
    study.add("sky", rounded_box((0.01, 3.2, 3.2), (LEFT - 0.9, 0.0, 0.9)))


def clutter(study):
    add, book = study.add, study.book
    # A shelf of books above the rail.
    add("shelf", rounded_box((1.70, 0.145, 0.024), (0.30, WALL - 0.066, 0.47), 0.002))
    add("brass", *(rounded_box((0.012, 0.110, 0.012), (x, WALL - 0.055, 0.452), 0.002) for x in (-0.40, 1.00)))
    rng = np.random.default_rng(8)
    x, covers = -0.42, ("navy", "bone", "clay", "slate", "ochre", "moss", "bone", "navy", "slate")
    for k in range(17):
        t, h = rng.uniform(0.016, 0.040), rng.uniform(0.165, 0.225)
        if k == 9:
            x += 0.16
        book((t, 0.118, h), covers[k % 9], at=(x + t / 2, WALL - 0.068 + rng.uniform(-0.004, 0.006), 0.482))
        x += t + 0.0008
    # Reference books lie flat on the desk, their spines to the room.
    z = 0.0
    for k, (t, d, h, cover, angle) in enumerate(((0.034, 0.170, 0.245, "navy", 4), (0.026, 0.155, 0.225, "bone", -5),
                                                  (0.019, 0.135, 0.190, "clay", 2))):
        flat = Rotation.from_euler("yz", [90, 0], degrees=True)
        corner = np.array([-h / 2, 0, t / 2])
        yaw = Rotation.from_euler("z", angle, degrees=True)
        book((t, d, h), cover, at=np.array([0.30, 0.565, z]) + yaw.apply(corner), turn=yaw * flat)
        z += t
    lamp(study)
    brushes(study)
    # Ink bottles with brass caps.
    for x, y, r, h, finish in ((-0.235, 0.52, 0.021, 0.046, "ink"), (-0.170, 0.565, 0.017, 0.056, "clay")):
        add(finish if finish == "ink" else "glaze", lathe([(0, 0), (0.92 * r, 0), (r, 0.003), (r, 0.72 * h),
            (0.93 * r, 0.80 * h), (0.52 * r, 0.86 * h), (0.52 * r, h), (0, h)], 64), at=(x, y, 0))
        add("rubber", lathe([(0, 0), (0.62 * r, 0), (0.62 * r, 0.013), (0.56 * r, 0.015), (0, 0.015)], 64), at=(x, y, h))
    # A mug of tea on a cork mat, a pencil and loose cards at the right.
    add("tan", lathe([(0, 0), (0.049, 0), (0.050, 0.001), (0.050, 0.004), (0.049, 0.005), (0, 0.005)], 72), at=(0.70, 0.36, 0))
    mug(study, (0.70, 0.36, 0.005))
    add("card", *(rounded_box((0.105, 0.148, 0.0006), (0.004 * k, 0.003 * k, 0.0004 + 0.0007 * k), 0.0002)
                  for k in range(9)), at=(0.80, 0.10, 0), turn=(0, 0, 14))
    pencil(study, (0.70, -0.06, 0.0037), 72, "yellow")
    pencil(study, (-0.44, 0.30, 0.0037), -28, "enamel")
    # The lid of the ink pad rests upside down behind it.
    tin = [rounded_box((0.0655, 0.0010, 0.0065), (0, s * 0.032, 0.0033), 0.0004) for s in (-1, 1)]
    tin += [rounded_box((0.0010, 0.0650, 0.0065), (s * 0.0325, 0, 0.0033), 0.0004) for s in (-1, 1)]
    add("rubber", *tin, rounded_box((0.0655, 0.0650, 0.0010), (0, 0, 0.0005), 0.0004), at=(-0.372, 0.012, 0), turn=(0, 0, 21))


def lamp(study):
    """An enamelled desk lamp, lit, at the back right."""
    x, y = 0.86, 0.60
    study.add("enamel", lathe([(0, 0), (0.078, 0), (0.080, 0.004), (0.078, 0.014), (0.020, 0.022), (0.012, 0.030),
                               (0, 0.030)], 96), at=(x, y, 0))
    joint, head = np.array([x, y, 0.33]), np.array([x - 0.17, y - 0.06, 0.45])
    study.add("brass", tube([(x, y, 0.02), joint], 0.0055, 20), tube([joint, head], 0.0048, 20),
              rounded_box((0.020, 0.020, 0.020), joint, 0.006, 3))
    shade = [(0.016, 0.052), (0.022, 0.050), (0.045, 0.030), (0.074, 0.0), (0.0752, 0.0005), (0.046, 0.032), (0.022, 0.053),
             (0.016, 0.055)]
    tilt = (14, -16, 0)
    study.add("enamel", lathe(shade[::-1], 96, 30), at=head - [0, 0, 0.05], turn=tilt)
    study.add("bulb", lathe([(0, -0.020), (0.012, -0.017), (0.020, -0.004), (0.018, 0.008), (0.010, 0.024), (0, 0.026)], 48),
              at=head - [0, 0, 0.026], turn=tilt)


def brushes(study):
    """A stoneware jar of brushes and carving tools."""
    x, y = -0.335, 0.60
    study.add("stoneware", lathe([(0, 0), (0.036, 0), (0.040, 0.004), (0.043, 0.040), (0.041, 0.085), (0.0425, 0.098),
                                  (0.0400, 0.099), (0.0375, 0.090), (0.0375, 0.012), (0, 0.010)], 96), at=(x, y, 0))
    rng = np.random.default_rng(6)
    for k in range(7):
        lean, way = rng.uniform(5, 11), k * 2 * np.pi / 7 + rng.uniform(-0.3, 0.3)
        up = np.array([np.sin(np.radians(lean)) * np.cos(way), np.sin(np.radians(lean)) * np.sin(way), 1.0])
        length = rng.uniform(0.165, 0.215)
        foot = np.array([x, y, 0.013]) - 0.018 * up * [1, 1, 0] / np.linalg.norm(up[:2])
        at = lambda s, foot=foot, up=up: foot + s * up
        study.add(("tan", "enamel", "clay", "tan", "slate", "ochre", "tan")[k],
                  tube([at(0), at(0.6 * length), at(length)], [0.0030, 0.0042, 0.0034], 16))
        study.add("brass", tube([at(length), at(length + 0.020)], [0.0036, 0.0042], 16))
        study.add("bristle", tube([at(length + 0.020), at(length + 0.032), at(length + 0.048)], [0.0042, 0.0058, 0.0008], 16))


def mug(study, at):
    body = [(0, 0.0), (0.030, 0.0), (0.036, 0.004), (0.039, 0.030), (0.040, 0.084), (0.0388, 0.0855), (0.0372, 0.084),
            (0.036, 0.030), (0.032, 0.010), (0, 0.008)]
    a = np.linspace(-1.25, 1.25, 24)
    handle = np.c_[0.036 + 0.026 * np.cos(a), np.zeros(24), 0.044 + 0.027 * np.sin(a)]
    turned = Rotation.from_euler("z", -40, degrees=True).as_matrix()
    study.add("glaze", lathe(body, 96), tube(handle, 0.0046, 16).moved(rotation=turned), at=at)
    study.add("bristle", lathe([(0.0365, 0.066), (0, 0.066)][::-1], 64), at=at)


def pencil(study, at, angle, finish):
    turn = (0, 90, angle)
    study.add(finish, lathe([(0, 0), (0.0036, 0), (0.0036, 0.150), (0, 0.150)], 6, 20), at=at, turn=turn)
    study.add("tan", lathe([(0, 0.150), (0.0036, 0.150), (0.0010, 0.167), (0, 0.167)], 24), at=at, turn=turn)
    study.add("ink", lathe([(0, 0.167), (0.0010, 0.167), (0.0002, 0.171), (0, 0.171)], 16), at=at, turn=turn)


def light(path, frames, fps):
    """Window daylight from the left, a warm lamp behind on the right, and the bounce of a pale room."""
    stage = new_stage(path, frames=frames, fps=fps)
    sky = UsdLux.DomeLight.Define(stage, "/World/Lights/Room")
    sky.CreateIntensityAttr(165.0)
    sky.CreateColorAttr((1.0, 0.965, 0.92))
    sky.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    area_light(stage, "/World/Lights/Window", (1.20, 1.26), (LEFT + 0.02, 0.05, 0.82), (0.05, -0.02, 0.0), 7600.0, DAY)
    area_light(stage, "/World/Lights/Bounce", (1.8, 1.2), (0.55, -1.75, 1.25), (0.0, 0.0, 0.05), 480.0, (1.0, 0.95, 0.87))
    area_light(stage, "/World/Lights/Lamp", 0.030, (0.685, 0.538, 0.405), (0.60, 0.42, 0.0), 26000.0, WARM)
    stage.Save()
    return Path(path)
