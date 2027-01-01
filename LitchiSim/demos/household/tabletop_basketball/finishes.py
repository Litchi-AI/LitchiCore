"""Finishes of the film: procedural maps, OmniSurface looks and the stage they are bound on."""

import os
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from pxr import UsdGeom
from scipy import fft
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

from litchisim.render.finish import encoded, linear, normal_map, save_map
from litchisim.render.ovrtx.film import (
    area_light,
    matrix,
    new_stage,
    omni_surface,
    write_mesh,
)
from litchisim.render.ovrtx.solids import merge, smoothstep

OAK = Path(__file__).resolve().parents[3] / "data/runtime/measure_board/oak_albedo.jpg"
TABLE = 1.74, 1.30  # metres covered by the worktop map
TABLE_PIXEL = 0.00025


class Studio:
    """The stage being written. Bodies follow recorded states and lights live in their own layer."""

    def __init__(self, folder, maps, model, poses, fps):
        self.stage = new_stage(folder / "game.usdc", frames=len(poses), fps=fps)
        self.lamps = new_stage(folder / "desk.usda")
        self.folder, self.maps = folder, maps
        self.m, self.poses = model, poses
        self.finishes, self.bodies = {}, {}
        self.count = 0

    def look(self, name, color, rough, specular=0.5, normal=None, tile=1.0, **extra):
        """Define a finish. Paths are maps, and one map tile covers ``tile`` metres."""
        inputs = dict(
            diffuse_reflection_weight=1.0, specular_reflection_weight=specular, **extra
        )
        for key, value in [
            ("diffuse_reflection_color", color),
            ("specular_reflection_roughness", rough),
            ("geometry_normal", normal),
        ]:
            if value is not None:
                image = isinstance(value, Path)
                inputs[key + "_image" * image] = value
        # Relative texture paths keep the recording movable.
        inputs = {
            k: Path(os.path.relpath(v, self.folder)) if isinstance(v, Path) else v
            for k, v in inputs.items()
        }
        surface = omni_surface(self.stage, f"/World/Looks/{name}", **inputs)
        self.finishes[name] = surface, tile

    def body(self, name):
        """The path of a frame that follows one recorded body."""
        k = self.m.body(name).id
        path = f"/World/Link{k}"
        if k not in self.bodies:
            xform = UsdGeom.Xform.Define(self.stage, path)
            self.bodies[k] = xform.AddTransformOp()
        return path

    def add(self, finish, *parts, parent="/World/Room"):
        """Place solids that share a finish."""
        surface, tile = self.finishes[finish]
        self.count += 1
        path = f"{parent}/{finish}_{self.count}"
        return write_mesh(self.stage, path, *merge(parts), surface, tile=tile)

    def light(self, name, size, eye, target, intensity, color):
        path = f"/World/Lights/{name}"
        area_light(self.lamps, path, size, eye, target, intensity, color)

    def save(self):
        d = mj.MjData(self.m)
        pose = np.eye(4)
        for i, q in enumerate(self.poses):
            d.qpos[:] = q
            mj.mj_kinematics(self.m, d)
            for k, op in self.bodies.items():
                pose[:3, :3], pose[:3, 3] = d.xmat[k].reshape(3, 3), d.xpos[k]
                op.Set(matrix(pose), i)
        self.stage.Save()
        self.lamps.Save()


def fractal(shape, cells, rng, slope=1.0):
    """Tileable noise, evenly spread over 0..1. ``cells`` counts the coarsest features (rows, columns)."""
    fy = fft.fftfreq(shape[0], 1 / shape[0])[:, None] / cells[0]
    fx = fft.rfftfreq(shape[1], 1 / shape[1])[None] / cells[1]
    f = np.hypot(fy, fx).astype(np.float32)
    gain = np.where(f < 1, f, np.maximum(f, 1) ** -(1 + slope))
    wave = fft.rfft2(rng.standard_normal(shape, np.float32), workers=-1)
    x = fft.irfft2(wave * gain, shape, workers=-1)
    return ndtr(x / x.std())


def ramp(a, b, x):
    return smoothstep((x - a) / (b - a))


def mix(a, b, w):
    return a * (1 - w) + b * w


def scratches(shape, count, length, rng, along=None, spread=np.pi):
    """Hairlines with uneven depth in 0..1. ``along`` is a preferred angle."""
    im = Image.new("L", shape[::-1])
    pen = ImageDraw.Draw(im)
    for _ in range(count):
        x, y = rng.uniform(0, shape[1]), rng.uniform(0, shape[0])
        a = rng.uniform(0, np.pi) if along is None else rng.normal(along, spread)
        s = np.linspace(-0.5, 0.5, 9) * rng.gamma(2.0, length / 2)
        bend = rng.normal(0, 0.12) * s * abs(s) / length
        u, v = x + s * np.cos(a) - bend * np.sin(a), y + s * np.sin(a) + bend * np.cos(a)
        pen.line(list(zip(u, v)), fill=int(rng.uniform(40, 255)))
    return np.asarray(im, np.float32) / 255


def write(folder, name, **maps):
    """Save the maps of one finish. Colours come in linear light."""
    paths = {}
    for kind, x in maps.items():
        draft = save_map(folder / f"draft_{name}.png", encoded(x) if kind == "color" else x)
        paths[kind] = draft.replace(folder / f"{name}_{kind}.png")
    (folder / f"{name}.txt").write_text("\n".join(maps))
    return paths


def baked(name):
    """Draw a finish once per film: later takes find its maps in the folder."""

    def wrap(draw):
        def maps(folder):
            index = folder / f"{name}.txt"
            if index.exists():
                return {k: folder / f"{name}_{k}.png" for k in index.read_text().split()}
            return write(folder, name, **draw())

        return maps

    return wrap


def oak():
    return linear(np.asarray(Image.open(OAK).convert("RGB"), np.float32) / 255)


@baked("table")
def table_maps():
    """A glued pine panel: finger-jointed staves cut from the scanned board, then years of play."""
    rng = np.random.default_rng(41)
    scan = oak()
    grey = scan.mean(2, keepdims=True)
    scan = mix(grey * np.array([1.24, 0.95, 0.60], np.float32), scan, 0.6)
    w, h = (round(a / TABLE_PIXEL) for a in TABLE)
    color = np.empty((h, w, 3), np.float32)
    seam = np.zeros((h, w), np.float32)
    tall = 260
    for y in range(0, h, tall):
        x = -int(rng.integers(0, 1500))
        while x < w:
            long = int(rng.integers(1100, 2000))
            oy, ox = rng.integers(0, 960 - tall), rng.integers(0, 2048 - long)
            stave = scan[oy : oy + tall, ox : ox + long]
            stave = stave[:: rng.choice([-1, 1]), :: rng.choice([-1, 1])]
            tint = np.exp(rng.normal(0, 0.15)) * np.array(
                [1, 1 + rng.normal(0, 0.012), 1 + rng.normal(0, 0.05)]
            )
            a, b = max(x, 0), min(x + long, w)
            rows = slice(y, min(y + tall, h))
            color[rows, a:b] = stave[: rows.stop - y, a - x : b - x] * tint
            seam[rows, a : a + 1] = 0.7
            x += long
        seam[y] = 1
    seam = gaussian_filter(seam, 0.7) * 1.5

    def field(cells, slope):
        small = Image.fromarray(fractal((h // 4, w // 4), cells, rng, slope))
        return np.asarray(small.resize((w, h), Image.BICUBIC))

    cloud, wear = field((5, 7), 0.8), field((14, 20), 0.6)
    lines = gaussian_filter(scratches((h, w), 1500, 150, rng), 0.5) * 1.4
    lines += gaussian_filter(scratches((h, w), 60, 700, rng), 0.7) * 1.4
    grain = (color.mean(2) / gaussian_filter(color.mean(2), 9) - 1).clip(-0.6, 0.3)
    color *= (1 + 0.25 * grain)[..., None]
    dirt = 0.05 * ramp(0.5, 1, cloud) + 0.55 * seam + 0.10 * lines
    color *= 0.62 * (1 - dirt)[..., None]
    rings = np.zeros((h, w), np.float32)
    yy, xx = np.ogrid[:h, :w]
    for cx, cy, r in [(-0.42, 0.21, 0.040), (0.05, 0.38, 0.036), (-0.30, -0.33, 0.041)]:
        d = np.hypot(xx * TABLE_PIXEL - 0.87 - cx, 0.65 - yy * TABLE_PIXEL - cy) - r
        rings += np.exp(-((d / 0.0011) ** 2)) * ramp(0.25, 0.7, wear)
    color *= (1 - 0.16 * rings)[..., None]
    rough = 0.36 + 0.16 * (wear - 0.5) + 0.10 * ramp(0.5, 1, cloud)
    rough = rough + 0.16 * lines + 0.25 * seam - 0.25 * grain + 0.1 * rings
    height = 1.2e-5 * grain - 6e-5 * seam - 7e-6 * lines
    return dict(color=color, rough=rough, normal=normal_map(height, TABLE_PIXEL))


def fingerprints(shape, count, rng, pixel):
    """Greasy ovals of ridges left by handling."""
    out = np.zeros(shape, np.float32)
    n = round(0.011 / pixel)
    y, x = np.mgrid[-n:n, -n:n] * pixel
    for _ in range(count):
        a = rng.uniform(0, np.pi)
        u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
        ridge = np.sin(2 * np.pi * np.hypot(u * 1.3, v + 0.004) / 0.00052)
        pad = ramp(1, 0.6, np.hypot(u / 0.0066, v / 0.0092))
        i, j = rng.integers(0, shape[0]), rng.integers(0, shape[1])
        rows, cols = np.arange(i, i + 2 * n) % shape[0], np.arange(j, j + 2 * n) % shape[1]
        out[np.ix_(rows, cols)] += pad * (0.55 + 0.45 * ridge) * rng.uniform(0.3, 1)
    return out


def moulded(folder, pigments):
    """Spark-eroded plastic in several pigments, with hairlines, dust and fingerprints.

    One tile is 0.16 m. Returns the shared roughness and normal maps and a colour map per pigment.
    """
    names = [*pigments, "rough", "normal"]
    paths = {k: folder / f"mould_{k}.png" for k in names}
    if (folder / "mould.txt").exists():
        return paths
    rng = np.random.default_rng(23)
    shape = 2048, 2048
    pixel = 0.16 / 2048
    grain = fractal(shape, (380, 380), rng, 1.0)
    haze = fractal(shape, (5, 5), rng, 0.7)
    lines = gaussian_filter(scratches(shape, 420, 170, rng), 0.6, mode="wrap") * 1.5
    prints = fingerprints(shape, 26, rng, pixel)
    dust = 0.010 * ramp(0.3, 1, haze) + 0.09 * lines + 0.008 * prints
    for name, tint in pigments.items():
        body = np.array(tint) * (0.95 + 0.10 * grain)[..., None]
        worn = mix(body, np.array([0.34, 0.33, 0.30]) + 0.4 * np.array(tint), dust[..., None])
        save_map(paths[name], encoded(worn))
    height = 6e-6 * grain - 3e-6 * lines
    rough = 0.27 + 0.09 * (haze - 0.4) + 0.06 * grain + 0.13 * lines + 0.10 * prints
    save_map(paths["rough"], rough)
    save_map(paths["normal"], normal_map(height, pixel))
    (folder / "mould.txt").write_text("\n".join(names))
    return paths


@baked("shell")
def shell_maps():
    """Painted robot covers: orange peel, handling and faint scuffs. One tile is 0.25 m."""
    rng = np.random.default_rng(61)
    shape = 1024, 1024
    pixel = 0.25 / 1024
    peel = fractal(shape, (90, 90), rng, 1.5)
    haze = fractal(shape, (4, 4), rng, 0.8)
    lines = gaussian_filter(scratches(shape, 60, 60, rng), 0.5, mode="wrap") * 1.4
    prints = fingerprints(shape, 14, rng, pixel)
    rough = 0.30 + 0.16 * ramp(0.4, 1, haze) + 0.12 * lines + 0.10 * prints
    color = (1 - 0.07 * ramp(0.55, 1, haze) - 0.10 * lines)[..., None]
    color = color * np.array([0.56, 0.56, 0.55])
    return dict(color=color, rough=rough, normal=normal_map(9e-6 * peel, pixel))


@baked("steel")
def steel_maps():
    """Rolled spring steel with its grain along u. One tile is 0.06 m."""
    rng = np.random.default_rng(3)
    grain = fractal((512, 512), (120, 3), rng, 0.4)
    haze = fractal((512, 512), (4, 4), rng, 0.8)
    return dict(color=(0.60 + 0.05 * grain - 0.10 * haze)[..., None] * np.array([1, 0.995, 0.98]),
        rough=0.20 + 0.10 * grain + 0.14 * haze,
        normal=normal_map(1.4e-6 * grain, 0.06 / 512),
    )


@baked("cord")
def cord_maps():
    """Three-strand braided cotton. One tile is one strand pitch along u and one turn in v."""
    rng = np.random.default_rng(13)
    v, u = (np.mgrid[:384, :192] + 0.5) / np.array([384, 192])[:, None, None]
    phase = (3 * v + u) % 1
    strand = np.sqrt(np.maximum(1 - (2 * phase - 1) ** 2, 0))
    lay = 0.5 + 0.5 * np.sin(2 * np.pi * (7 * phase - 3 * u))
    fuzz = fractal((384, 192), (24, 12), rng, 0.5)
    height = 1.9e-4 * strand + 1.6e-5 * lay * strand
    color = np.array([0.74, 0.70, 0.61]) * (
        0.42 + 0.58 * ramp(0, 0.75, strand) - 0.07 * lay - 0.10 * fuzz
    )[..., None]
    span = np.array([2 * np.pi * 0.00088 / 384, 0.0030 / 192])
    dy, dx = np.gradient(height, *span)
    n = np.dstack([-dx, dy, np.ones_like(dx)])
    n = 0.5 + 0.5 * n / np.linalg.norm(n, axis=2, keepdims=True)
    return dict(color=color, normal=n)


@baked("wall")
def wall_maps():
    """Rolled emulsion with a few rubs and touched-up patches. One tile is 1.6 m."""
    rng = np.random.default_rng(51)
    shape = 2048, 2048
    pixel = 1.6 / 2048
    stipple = fractal(shape, (420, 420), rng, 0.8)
    haze = fractal(shape, (4, 4), rng, 0.8)
    rubs = gaussian_filter(scratches(shape, 90, 160, rng, 0.0, 0.5), 0.8, mode="wrap") * 2
    tone = (0.90 + 0.18 * haze + 0.05 * stipple + 0.5 * rubs)[..., None]
    return dict(color=tone * np.array([0.036, 0.071, 0.092]),
        rough=0.55 + 0.12 * haze,
        normal=normal_map(1.6e-4 * stipple, pixel),
    )


@baked("floor")
def floor_maps():
    """Speckled vinyl tiles, 0.4 m wide, in two close greys. One map is 0.8 m."""
    rng = np.random.default_rng(57)
    shape = 1600, 1600
    fleck = fractal(shape, (260, 260), rng, 0.4)
    haze = fractal(shape, (4, 4), rng, 0.8)
    half = np.arange(1600) // 800
    check = (half[:, None] + half[None]) % 2
    edge = np.minimum(np.arange(1600) % 800, 799 - np.arange(1600) % 800)
    gap = np.exp(-((np.minimum(edge[:, None], edge[None]) / 1.6) ** 2))
    tone = (0.13 + 0.17 * check) * (0.9 + 0.2 * fleck) * (1 - 0.12 * haze) * (1 - 0.6 * gap)
    return dict(color=tone[..., None] * np.array([1, 0.955, 0.87]),
        rough=0.32 + 0.22 * haze,
        normal=normal_map(-2e-4 * gap, 0.0005),
    )


def define(sc):
    """Every finish that is not tied to a single part."""
    maps, look = sc.maps, sc.look
    pigments = dict(
        teal=(0.010, 0.165, 0.135),
        navy=(0.014, 0.046, 0.078),
        milk=(0.80, 0.745, 0.60),
        red=(0.62, 0.028, 0.014),
        tangerine=(0.80, 0.17, 0.020),
        yellow=(0.74, 0.40, 0.05),
    )
    mould, shell, steel = moulded(maps, pigments), shell_maps(maps), steel_maps(maps)
    look("wood", **table_maps(maps), specular=0.55, tile=TABLE)
    look("wall", **wall_maps(maps), specular=0.35, tile=1.6)
    look("floor", **floor_maps(maps), specular=0.5, tile=0.8)
    for name in pigments:
        look(name, mould[name], mould["rough"], 0.55, mould["normal"], 0.16,
             round_edges_radius=0.0003)
    look("enamel", (0.62, 0.040, 0.012), mould["rough"], 0.5, tile=0.16, coat_weight=0.8,
         coat_roughness=0.10)
    look("brass", (0.72, 0.47, 0.17), 0.26, 1.0, tile=0.06, metalness=1.0)
    look("steel", **steel, specular=1.0, tile=0.06, metalness=1.0)
    look("cord", **cord_maps(maps), rough=0.85, specular=0.2, tile=1.0,
         diffuse_reflection_roughness=0.6)
    # The robots.
    look("shell", **shell, specular=0.6, tile=0.25, round_edges_radius=0.0004)
    look("trim", (0.36, 0.37, 0.385), shell["rough"], 0.7, shell["normal"], 0.25)
    look("joint", (0.024, 0.025, 0.028), shell["rough"], 0.55, shell["normal"], 0.25,
         round_edges_radius=0.0003)
    look("rubber", (0.020, 0.021, 0.024), 0.58, 0.4, mould["normal"], 0.05)
    # The room.
    look("black", (0.018, 0.018, 0.019), 0.42, 0.5)
    look("white", (0.70, 0.69, 0.65), 0.45, 0.5)
    look("paper", (0.80, 0.78, 0.71), 0.75, 0.3)
