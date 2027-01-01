"""Object-local surfaces for the lime slicing counter only."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, UsdShade
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from litchisim.render.ovrtx.film import omni_surface

from .bar import STEEL, Counter
from .citrus import Citrus, bind


def write_maps(folder, name, color, relief, roughness):
    """Encode height slopes in tangent space. Image rows run downwards."""
    dy, dx = np.gradient(relief)
    n = np.stack((-dx, dy, np.ones_like(dx)), -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    for suffix, data in (("", color), ("_n", 127.5 * (1 + n)), ("_r", 255 * roughness)):
        Image.fromarray(np.clip(data, 0, 255).astype("uint8")).save(
            folder / f"{name}{suffix}.png", compress_level=2
        )


def finish(look, name, **inputs):
    path = Path(look.folder.name)
    return omni_surface(
        look.s,
        "/World/Finishes/" + name,
        diffuse_reflection_color_image=path / f"{name}.png",
        geometry_normal_image=path / f"{name}_n.png",
        specular_reflection_roughness_image=path / f"{name}_r.png",
        **inputs,
    )


def steel_maps(folder):
    rng = np.random.default_rng(82)
    h, w = 768, 2048
    y, x = np.mgrid[:h, :w].astype("f")
    # Finish grinding runs along the spine. The lower 12 mm are honed separately.
    grind = gaussian_filter(rng.standard_normal((h, w), "f"), (0.4, 15)) * 9
    edge = y > h * (1 - 0.012 / 0.063)
    across = gaussian_filter(rng.standard_normal((h, w), "f"), (5, 0.4)) * 5
    grit = np.where(edge, across, grind)
    u, v = (x - 1730) / 88, (y - 182 + 0.21 * (x - 1730)) / 125
    r = np.hypot(u, v)
    print_mark = np.exp(-1.3 * r**2) * (0.65 + 0.35 * np.sin(124 * r + 3 * u * v))
    haze = gaussian_filter(rng.standard_normal((h, w), "f"), 18) * 64
    value = np.where(edge, 232, 189) + 6.5 * grit + 2.0 * haze - 7 * print_mark
    rough = np.where(edge, 0.19, 0.31) + 0.045 * grit + 0.018 * haze + 0.18 * print_mark
    write_maps(folder, "steel", value[..., None] * [0.961, 0.988, 1.0], grit * 0.037, rough)


def _oak_strip(width, height, heart, rng):
    """Growth rings seen in a shallow, slightly oblique cut through the log."""
    def field(rows, cols):
        grid = Image.fromarray(rng.standard_normal((rows, cols), dtype="f"))
        return np.asarray(grid.resize((width, height), Image.Resampling.BICUBIC))

    x = np.arange(width, dtype="f")[None, :]
    y = np.arange(height, dtype="f")[:, None]
    bend = 8 * field(4, 7) + 2.1 * field(16, 30) + 0.55 * field(54, 116)
    depth = 350 + rng.uniform(-0.055, 0.055) * x + 15 * field(2, 4)
    radius = np.hypot(y - heart + bend, depth)
    phase = radius / rng.uniform(19, 33) + 0.18 * field(6, 11)
    earlywood = np.exp(-((phase - np.round(phase)) / 0.138) ** 2)
    fibres = 4.8 * field(200, 32) + 3.2 * field(420, 118)
    tone = 7.4 * field(17, 6) + 4.6 * field(53, 15) + fibres + 4.2 - 17 * earlywood
    return np.array([159, 123, 84], "f") + tone[..., None]


def board_maps(folder):
    """Six oiled staves, scored by short cuts and longer draw strokes."""
    w, h = 4096, 3072
    rng = np.random.default_rng(782)
    grain_rng = np.random.default_rng(3501)
    wood = np.empty((h, w, 3), "f")
    seams = np.zeros((h, 1), "f")
    for start in range(0, h, 512):
        strip = _oak_strip(w, 512, int(rng.integers(-88, 600)), grain_rng)
        wood[start:start + 512] = strip * rng.uniform(0.88, 1.02)
        seams[start:start + 2] = 1

    sheet = Image.new("L", (w, h))
    draw = ImageDraw.Draw(sheet)
    for i in range(2800):
        p = rng.normal((w * 0.48, h * 0.5), (800, 625))
        angle = rng.normal(-0.22, 0.30) if i % 3 else rng.uniform(-np.pi, np.pi)
        d = rng.uniform(12, 386) * np.array((np.sin(angle), np.cos(angle)))
        draw.line([tuple(p - d), tuple(p + d)], int(rng.integers(48, 255)), 1 + (i % 5 == 0))
    marks = np.asarray(sheet, "f") / 255
    pores = rng.standard_normal((h, w), "f")
    tint = 4.5 * pores + 22 * marks - 21 * seams
    wood *= np.array([0.89, 0.825, 0.75], "f")
    wood += tint[..., None]
    grain = wood[..., 1] - gaussian_filter(wood[..., 1], 2)
    relief = grain * 0.014 - 0.61 * marks - 0.27 * seams
    rough = 0.46 + 0.17 * marks + 0.004 * grain + 0.03 * pores
    write_maps(folder, "oak", wood, relief, rough)


class JuiceCounter(Counter):
    board_edge = (0.24, 0.124, 0.060)

    def __init__(self, citrus):
        super().__init__(citrus)
        steel_maps(citrus.folder)
        self.knife = finish(
            citrus, "steel", metalness=0.94, specular_reflection_anisotropy=0.26
        )

    def coat(self, color, finish):
        token = (tuple(color), finish)
        if token in self.palette:
            return self.palette[token]
        mat = super().coat(color, finish)
        shader = UsdShade.Shader.Get(self.s, mat.GetPath().AppendChild("surface"))
        if finish == "metal":
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.73)
        if finish == "rubber":
            shader.GetInput("diffuseColor").Set((0.035, 0.044, 0.057))
        roughness = {"satin": 0.33, "rubber": 0.55, "metal": 0.32}
        if finish in roughness:
            shader.GetInput("roughness").Set(roughness[finish])
        return mat

    def board_material(self):
        board_maps(self.look.folder)
        return finish(self.look, "oak", diffuse_reflection_weight=1.0)

    def mesh(self, v, f, col=STEEL, finish="steel", parent="/World/Bar", smooth=False):
        mesh = super().mesh(v, f, col, finish, parent, smooth)
        if finish == "blade":
            uv = v[:, 1:] / [0.182, 0.063] + [0.5, 0.0]
            bind(mesh, self.knife, uv)
        return mesh

    def build(self):
        super().build()
        # Wall finishes sit in front of the existing cabinets. Leave the
        # counter and both moving arms a full aisle of clear space.
        rng = np.random.default_rng(22)
        for side in range(2):
            def panel(p, size, color, kind="porcelain"):
                if side:
                    p, size = [p[1], p[0], p[2]], [size[1], size[0], size[2]]
                self.box(p, size, color, kind)

            panel([0.59, 2.319, 0.525], [3.45, 0.002, 0.88], (0.24, 0.24, 0.21), "vinyl")
            for row in range(7):
                for col in range(-4, 9):
                    x = (col + 0.5 * (row % 2)) * 0.247
                    color = np.array([0.646, 0.686, 0.651]) * rng.uniform(0.89, 1.04)
                    panel([x, 2.314, 0.147 + 0.124 * row], [0.244, 0.008, 0.121], color)
            panel([0.47, 2.178, 0.290], [2.95, 0.264, 0.032], (0.32, 0.164, 0.075), "satin")
            panel([0.47, 2.082, 0.269], [2.88, 0.025, 0.010], STEEL, "steel")
            for i in range(5):
                x = -0.52 + 0.54 * i
                panel([x, 2.30, 0.192], [0.031, 0.018, 0.164], STEEL, "steel")
                panel([x, 2.202, 0.264], [0.031, 0.18, 0.02], STEEL, "steel")

            for i in range(13):
                x = -0.86 + i * 0.222
                y = rng.uniform(2.149, 2.176)
                xy = [y, x] if side else [x, y]
                if (i + side) % 4 == 1:
                    for j in range(2 + (i % 3)):
                        self.lathe(
                            [*xy, 0.306 + 0.025 * j],
                            [(0, 0), (0.052, 0), (0.065, 0.012), (0.088, 0.060),
                             (0.088, 0.067), (0.082, 0.067), (0.051, 0.009), (0, 0.009)],
                            (0.79, 0.78, 0.65) if i % 2 else (0.17, 0.31, 0.32),
                            "porcelain",
                        )
                elif (i + side) % 4 == 2:
                    for dx in (-0.049, 0.046):
                        cup = [y, x + dx] if side else [x + dx, y]
                        self.lathe(
                            [*cup, 0.306],
                            [(0, 0), (0.034, 0), (0.041, 0.129), (0.038, 0.129),
                             (0.031, 0.009), (0, 0.009)],
                            STEEL, "glass",
                        )
                elif i % 3:
                    self.lathe(
                        [*xy, 0.306],
                        [(0, 0), (0.043, 0), (0.048, 0.009), (0.048, 0.153),
                         (0.043, 0.166), (0.041, 0.170), (0, 0.170)],
                        (0.34, 0.112, 0.04), "porcelain",
                    )
                    self.cylinder([*xy, 0.486], 0.044, 0.020, (0.45, 0.26, 0.125), "satin")


def noise(rng, shape, sigma):
    """Periodic fields, sampled near their own bandwidth for the large scales."""
    scale = max(1, int(sigma / 2))
    size = tuple(n // scale for n in shape)
    field = gaussian_filter(rng.standard_normal(size, "f"), sigma / scale, mode="wrap")
    field /= field.std()
    if scale == 1:
        return field
    image = Image.fromarray(np.pad(field, 2, mode="wrap"))
    extent = (2, 2, size[1] + 2, size[0] + 2)
    return np.asarray(image.resize(shape[::-1], Image.Resampling.BICUBIC, box=extent))


def skin_maps(folder, rng):
    """One turn around the fruit and one axial length, about 0.05 mm per texel."""
    h, w = 2048, 4096
    sample = rng.random((24500, 2)) * [w, h]
    radii = rng.uniform(2.0, 5.6, len(sample))
    tree = cKDTree(sample, boxsize=[w, h])
    d = np.empty((h, w), "f")
    for start in range(0, h, 128):
        y, x = np.mgrid[start:start + 128, :w]
        distance, i = tree.query(np.stack((x, y), -1))
        d[start:start + 128] = distance / radii[i]
    pit = np.exp(-1.15 * d**2)
    lip = np.exp(-6.0 * (d - 1.32)**2)
    tone = 0.42 + 0.16 * noise(rng, d.shape, 128) + 0.057 * noise(rng, d.shape, 20)
    grain = noise(rng, d.shape, 1.5)
    tint = 0.06 * grain - 0.32 * pit + 0.14 * lip
    t = np.clip(tone + tint, 0, 1)
    color = np.stack((30 + 110 * t, 81 + 96 * t, 13 + 19 * t), -1)
    relief = 0.53 * noise(rng, d.shape, 7.0) + 0.115 * grain - 1.68 * pit + 0.45 * lip
    rough = 0.259 + 0.063 * grain + 0.14 * pit - 0.05 * lip
    write_maps(folder, "skin", color, relief, rough)


def flesh_maps(folder, rng):
    """Wet radial juice vesicles and a matte pith band in section space."""
    t = np.linspace(-1.04, 1.04, 2048, dtype="f")
    x, y = np.meshgrid(t, -t)
    grain = noise(rng, x.shape, 1.7)
    drift = noise(rng, x.shape, 13)
    pigment = noise(rng, x.shape, 54)
    a = np.arctan2(y + 0.009 * pigment, x + 0.004 * drift)
    r = np.hypot(x, y) + 0.002 * drift + 0.0009 * grain
    spokes = 9 * (a + 0.044 * np.sin(3 * a) + 0.024 * np.cos(5 * a + r)) / (2 * np.pi)
    gap = np.abs((spokes + 0.5) % 1 - 0.5) * np.maximum(0.13, r)
    septa = np.clip((0.014 - gap) * 115, 0, 1)
    core = np.clip((0.091 - r + 0.011 * pigment + 0.004 * drift) * 66, 0, 1)
    rind = np.clip((r - 0.852 + 0.008 * pigment + 0.005 * drift) * 70, 0, 1)
    pith = np.maximum(np.maximum(septa, core), rind)
    skin = np.clip((r - 0.917 + 0.003 * drift) * 140, 0, 1)

    tree = cKDTree(rng.random((13900, 2)), boxsize=1.0)
    shades = rng.standard_normal(tree.n, "f")
    uv = np.stack((a / (2 * np.pi), (r + 0.005 * drift) / 10), -1)
    d, index = tree.query(uv.astype(float) % 1.0, k=2)
    cells = np.clip((d[..., 1] - d[..., 0]) * 460, 0, 1).astype("f")
    value = shades[index[..., 0]]
    shade = 0.47 + 0.115 * value + 0.074 * pigment + 0.045 * grain + 0.21 * (1 - cells)
    color = np.stack((132 + 101 * shade, 153 + 84 * shade, 55 + 108 * shade), -1)
    white = np.array([231, 231, 174], "f") + (grain * 9 + 7 * drift)[..., None]
    color += (white - color) * pith[..., None]
    edge = np.array([70, 121, 18], "f") + (grain * 15 + 10 * pigment)[..., None]
    color += (edge - color) * skin[..., None]
    relief = (1.18 * cells + 0.20 * value) * (1 - pith) + 0.43 * pith + 0.084 * grain
    rough = 0.142 + 0.04 * grain + 0.28 * pith - 0.13 * skin
    write_maps(folder, "flesh", color, relief, rough)
    # Suppress transmission on the dense rind, pith and segment membranes.
    Image.fromarray((76 * (1 - pith)).astype("uint8")).save(folder / "sacs.png")


def whorl(uv, x):
    """A gentle twist down the long axis, evaluated in unstrained fruit space."""
    angle = 0.31 * x + 0.06 * np.sin(x * 4)
    c, s = np.cos(angle), np.sin(angle)
    u, v = (uv - 0.5).T
    return 0.5 + np.column_stack((u * c - v * s, u * s + v * c))


class FreshLimes(Citrus):
    def __init__(self, stage, file):
        self.s = stage
        self.folder = Path(file).with_name(Path(file).stem + "_maps")
        self.folder.mkdir(exist_ok=True)
        rng = np.random.default_rng(934)
        skin_maps(self.folder, rng)
        flesh_maps(self.folder, rng)
        self.rind = finish(self, "skin", specular_reflection_ior=1.48, coat_weight=0.17,
                           coat_roughness=0.28, diffuse_reflection_weight=1.0)
        # The cut faces are open surfaces. Thin-walled scattering avoids a fictitious volume.
        self.pulp = finish(
            self, "flesh", diffuse_reflection_weight=1.0, specular_reflection_ior=1.41,
            coat_weight=0.20, coat_roughness=0.14,
            enable_diffuse_transmission=True,
            subsurface_weight_image=Path(self.folder.name) / "sacs.png",
            subsurface_transmission_color=(0.68, 0.84, 0.28), thin_walled=True,
        )
