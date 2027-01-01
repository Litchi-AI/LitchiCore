"""Photographic film of a recorded strike: the mallet, the money, the cameras and the edit.

The record is replayed as it is. This file, glaze.py, room.py and textures.py decide only how it looks.
"""

import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, UsdShade
from scipy.interpolate import PchipInterpolator

from demos.industrial.insole_trimming.replay import CARBON, CERAMIC, RUBBER, STEEL, Replay
from litchisim.render.finish import encode_frames, encoded, linear
from litchisim.render.ovrtx.film import film_camera, omni_surface, write_mesh
from litchisim.render.ovrtx.solids import Part, creased, merge, rounded_box, unit
from litchisim.render.ovrtx.solids import lathe as revolve
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.usd import set_mdl_surface
from litchisim.render.ovrtx.workshop import Workshop

from . import glaze, room, textures
from .glaze import ceramic, covers, details, shell_surface  # noqa: F401
from .scene import HEAD, MONEY, RADIUS, M, model
from .simulate import FPS

RATE = 25
PASS = 32  # samples the renderer takes at once; some links coming to rest restart a second pass for ever
LEAD = 16  # recorded moments rendered before each shot and dropped, while the renderer settles
SOURCE = Path(__file__).resolve().with_name("finish.mdl")


class Film(Replay):
    """Recorded poses and the manufacturer's robot meshes, with photographic materials."""

    def __init__(self, path, m, poses):
        Workshop.__init__(self, path, len(poses))
        self.m, self.poses, self.fps = m, poses, float(RATE)
        self.s.SetDefaultPrim(self.s.GetPrimAtPath("/World"))
        self.looks = {}
        self.coat = "broken"  # glaze of the fragment being drawn

    def map(self, name):
        return Path("maps", name if "." in name else f"{name}.png")

    def local(self, name):
        """Anchor assets at this layer, so the film folder can move."""
        shader = UsdShade.Shader.Get(self.s, f"/World/Looks/{name}/Surface")
        for value in shader.GetInputs():
            if value.GetTypeName() == Sdf.ValueTypeNames.Asset:
                value.Set(Sdf.AssetPath("./" + value.Get().path))

    def look(self, name, **inputs):
        inputs = dict(diffuse_reflection_weight=1.0) | inputs
        self.looks[name] = omni_surface(self.s, f"/World/Looks/{name}", **inputs)
        self.local(name)

    def finish(self, name, **inputs):
        self.looks[name] = UsdShade.Material.Define(self.s, f"/World/Looks/{name}")
        set_mdl_surface(self.looks[name], f"/World/Looks/{name}/Surface", "./finish.mdl", "Finish", inputs)

    def put(self, path, part, look, tile=1.0):
        return write_mesh(self.s, path, *part, self.looks[look], tile=tile)

    def geo(self, v, f, color, finish, parent, smooth=False):
        self.count += 1
        look = {CERAMIC: "shell", CARBON: "carbon", STEEL: "steel", RUBBER: "pad"}[color]
        return self.put(f"{parent}/mesh{self.count}", creased(v, f), look)

    def robots(self):
        self.finish("shell", base_color=(0.60, 0.61, 0.60), roughness=0.34, smudge=0.10, smudge_frequency=45.0,
                    mottle=0.035, relief_strength=0.03, relief_frequency=2600.0)
        self.finish("carbon", base_color=(0.022, 0.024, 0.027), roughness=0.42, smudge=0.10, mottle=0.12,
                    relief_strength=0.06, relief_frequency=2400.0)
        self.finish("steel", base_color=(0.56, 0.57, 0.58), roughness=0.28, metalness=1.0, smudge=0.08)
        self.finish("pad", base_color=(0.030, 0.034, 0.040), roughness=0.62, specular=0.6, smudge=0.10)
        super().robots()


def disc(rx, ry, z, sign):
    a = np.linspace(0, 2 * np.pi, 65)
    v = np.vstack([[0, 0, z], np.c_[rx * np.cos(a), ry * np.sin(a), np.full(65, z)]])
    f = np.c_[np.zeros(64, int), np.arange(64) + 1, np.arange(64) + 2][:, ::sign]
    return Part(v * M, f, np.tile([0, 0, float(sign)], (66, 1)), v[:, :2] / 24 + 0.5)


def lathe(sc, rows, col, finish="", axis=2, n=64):
    """Turn (height, half width, half depth) rows in mm, in the look ``col`` with its grain lengthwise.

    ``finish`` is the look of the two flat ends; without it the part stays open. ``axis`` 0 lies along the head.
    """
    z, a, b = np.array(rows, float).T
    part = revolve(np.c_[a, z], n)
    ratio = np.interp(part.v[:, 2], z, b / a)
    stretch = np.stack([np.ones_like(ratio), ratio, np.ones_like(ratio)], 1)
    part = Part(part.v * stretch * M, part.f, unit(part.n / stretch), part.uv[:, ::-1] * M)
    turn = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]]) if axis == 0 else np.eye(3)
    at = [0, 0, 29.5 * M if axis == 0 else 0.0]
    sc.count += 1
    path = f"{sc.parent}/turned{sc.count}"
    sc.put(path, part.moved(at, turn), col, (0.19, 2 * np.pi * a.max() * M))
    if finish:
        ends = merge(disc(a[k], b[k], z[k], sign) for k, sign in ((0, -1), (-1, 1)))
        sc.put(f"{path}ends", ends.moved(at, turn), finish)


def hammer(sc):
    sc.parent = sc.anchor(sc.m.body("hammer").id)
    sc.finish("rubber", base_color=(0.020, 0.020, 0.021), roughness=0.50, specular=0.8, smudge=0.17,
              smudge_frequency=110.0, mottle=0.30, mottle_frequency=70.0, relief_strength=0.22,
              relief_frequency=1800.0)
    sc.finish("grip", base_color=(0.017, 0.020, 0.024), roughness=0.60, specular=0.6, smudge=0.10,
              relief_strength=0.9, relief_frequency=1300.0)
    sc.finish("band", base_color=(0.045, 0.110, 0.140), roughness=0.45, smudge=0.08)
    sc.look("hickory", diffuse_reflection_color_image=sc.map("oak_albedo.jpg"), diffuse_reflection_weight=0.72,
            specular_reflection_weight=0.8, specular_reflection_roughness=0.40,
            geometry_normal_image=sc.map("oak_normal.jpg"))
    sc.look("end", diffuse_reflection_color_image=sc.map("end_color"), specular_reflection_weight=0.4,
            specular_reflection_roughness=0.6)
    lathe(sc, [(x, r, r) for x, r in [(-46, 22.1), *HEAD, (48, 22.0)]], "rubber", "rubber", 0, 96)
    for x in (-32.0, 32.0):
        lathe(sc, [(x - 1, 25.3, 25.3), (x, 25.7, 25.7), (x + 0.9, 25.3, 25.3)], "rubber", axis=0, n=96)
    lathe(sc, [(0, 10.1, 8.1), (0.7, 11, 9), (7, 12, 9.8), (52, 13, 10), (65, 11.8, 9), (125, 10.1, 8.7),
               (163, 14, 13), (170, 14, 13)], "hickory", "end", n=96)
    lathe(sc, [(159, 12, 10.4), (161, 16, 14.0), (165, 18, 16.7), (173, 17.7, 16.3), (227, 17.8, 16.4),
               (262, 17.6, 16.0), (271, 19.2, 17.8), (275, 18, 17), (276, 16.0, 15.0)], "grip", "grip", n=96)
    for z in (166, 169, 266):
        lathe(sc, [(z, 17.6, 16.1), (z + 0.25, 18.22, 16.89), (z + 1.5, 18.22, 16.89), (z + 2, 17.6, 16.1)],
              "band", n=96)


def money(sc):
    for name in ("brass", "worn", "nickel"):
        sc.look(name, diffuse_reflection_color_image=sc.map(f"{name}_color"), metalness=0.96,
                specular_reflection_roughness_image=sc.map("coin_rough"), geometry_normal_image=sc.map("coin_normal"))
    r = RADIUS
    low = [(0.0, -0.89), (r - 1.0, -0.89), (r - 0.72, -1.13), (r - 0.29, -1.15), (r, -0.95)]
    blank = revolve(np.array([*low, *((x, -z) for x, z in low[::-1])]) * M, 72, crease=60)
    reeds = merge(rounded_box([0.00014, 0.00023, 0.0015], [r * M, 0, 0], 0.00005, 1).moved(rotation=turn)
                  for turn in (rotation(a) for a in np.arange(72) * np.pi / 36))
    solid = merge([blank, reeds])
    rng = np.random.default_rng(8)
    for i in range(MONEY):
        path = sc.anchor(sc.m.body(f"coin{i}").id)
        side = np.where(solid.n[:, 2] < -0.2, -1.0, 1.0)
        uv = (solid.v[:, :2] * np.c_[side, np.ones_like(side)]) @ rotation(rng.uniform(0, 2 * np.pi))[:2, :2].T
        look = "nickel" if i % 3 == 2 else ("brass", "worn")[i // 3 % 2]
        sc.put(f"{path}/coin", solid._replace(uv=uv + textures.COIN / 2), look, textures.COIN)


def rotation(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def edit(data):
    """Real time, then the same recording sampled more densely through impact."""
    if str(data["mode"]) != "break":
        return np.arange(0, len(data["poses"]), FPS // 25), 0
    main = np.arange(0, 804, 12)
    slow = np.r_[
        np.arange(288, 324, 3),
        np.arange(324, 366),
        np.arange(366, 450, 2),
        np.arange(450, 558, 4),
        np.arange(558, 714, 12),
    ]
    return np.r_[main, slow], len(main)


def view(t, cut):
    """Eyes and targets of the original camera, kept for like-for-like comparison."""
    def ease(a, b):
        u = np.clip((t - a) / (b - a), 0.0, 1.0)[:, None]
        return u * u * (3.0 - 2.0 * u)

    target = np.full((len(t), 3), [39.0, 0.0, 163.0])
    delta = np.full_like(target, [-244.0, -638.0, 313.0])
    slide = ease(1.08, 1.67)
    target += slide * [-61, 0, -89]
    delta += ease(0, 1.12) * [46, 48, -17] + slide * [37, 20, 123]
    if cut:
        slide = ease(1.105, 1.37)
        high = ease(1.35, 2.33)
        target[cut:] = ([-48, 0, 82] + slide * [7, 10, -48] + high * [-2, -2, -15])[
            cut:
        ]
        delta[cut:] = (
            [-151.0, -282.0, 169.0] + slide * [-13, -52, 148] + high * [115, 141, 41]
        )[cut:]
    return (target + delta) * M, target * M


def path(rows, at):
    """A camera move without overshoot through (film second, x, y, z) rows, in metres."""
    rows = np.array(rows, float)
    return PchipInterpolator(rows[:, 0], rows[:, 1:], axis=0)(np.clip(at, rows[0, 0], rows[-1, 0]))


def compose(data, frames, cut):
    """Eyes, aims, focus points, lenses and stops for recorded samples; the replay starts at ``cut``."""
    frames = np.asarray(frames)
    second = frames / FPS
    eye = path([(0, -0.215, -0.86, 0.235), (1.12, -0.200, -0.83, 0.245), (1.95, -0.150, -0.70, 0.52),
                (2.70, -0.135, -0.68, 0.54)], second)
    aim = path([(0, 0.045, 0, 0.142), (1.12, 0.040, 0, 0.134), (1.95, -0.010, 0.035, 0.040),
                (2.70, -0.012, 0.038, 0.036)], second)
    focus = path([(0, -0.055, -0.045, 0.10), (1.15, -0.055, -0.045, 0.10), (1.8, -0.02, 0.0, 0.01)], second)
    lens, stop = np.full(len(frames), 47.0), np.full(len(frames), 8.0)
    if cut:
        moments, start = edit(data)
        k = np.interp(frames[cut:], moments[start:], np.arange(len(moments) - start)) / RATE
        eye[cut:] = path([(0, -0.225, -0.485, 0.215), (1.0, -0.218, -0.478, 0.220), (2.6, -0.175, -0.430, 0.430),
                          (5.4, -0.130, -0.395, 0.520)], k)
        aim[cut:] = path([(0, -0.034, -0.004, 0.094), (1.0, -0.034, -0.004, 0.093), (2.6, -0.026, 0.010, 0.026),
                          (5.4, -0.022, 0.041, 0.006)], k)
        focus[cut:] = path([(0, -0.055, -0.045, 0.10), (1.1, -0.055, -0.045, 0.10), (3.2, -0.03, -0.01, 0.02)], k)
        lens[cut:], stop[cut:] = 47.0, 16.0
    return eye, aim, focus, lens, stop


def bench(data, frames, cut):
    """The original camera in the terms of ``compose``: a 32 degree lens in focus throughout."""
    eye, aim = view(np.asarray(frames) / FPS, cut)
    return eye, aim, aim, 20.25 / 2 / np.tan(np.radians(16)), 22.0


def author(data, frames, shot, folder):
    """Write the maps, the stage and its light into ``folder``, with paths relative to it."""
    pieces = glaze.record_pieces(data)
    textures.bake(folder / "maps", *glaze.history(pieces, glaze.coats(data)))
    shutil.copy(SOURCE, folder / SOURCE.name)
    m = model(int(data["hz"]), {})
    sc = Film(folder / "bank.usdc", m, data["poses"][frames])
    sc.robots()
    room.furnish(sc, m.geom("table").size[1])
    hammer(sc)
    ceramic(sc, data, frames)
    money(sc)
    film_camera(sc.s, "/World/ReleaseCamera", *shot)
    sc.save()
    return folder / "bank.usdc", room.light(folder / "light.usda")


def develop(files, fine=1):
    """Average ``fine`` x ``fine`` pixels in linear light, then mild contrast, corner falloff and grain."""
    rng = np.random.default_rng(1)
    light = linear(np.arange(256) / 255)
    for file in files:
        x = light[np.asarray(Image.open(file).convert("RGB"))]
        h, w = x.shape[0] // fine, x.shape[1] // fine
        x = encoded(x.reshape(h, fine, w, fine, 3).mean((1, 3)))
        v, u = np.ogrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j]
        x = x * (1 - 0.10 * ((u * u + v * v) / 2) ** 1.5)[..., None]
        x = x + 0.10 * (x - 0.5) * 4 * x * (1 - x)
        x = x + rng.normal(0, 0.006, (h, w, 1)) * (1 - 0.5 * x)
        yield np.round(255 * np.clip(x, 0, 1)).astype(np.uint8)


def film(data, folder, python, width, spp, selection, camera):
    """Film the record into ``folder`` through ``camera``, either ``compose`` or ``bench``."""
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    frames, cut = edit(data) if selection is None else selection
    shots = [np.asarray(s) for s in ((frames[:cut], frames[cut:]) if cut else (frames,)) if len(s)]
    leads = [s[min(LEAD, len(s) - 1) : 0 : -1] for s in shots]
    timeline = np.concatenate([x for pair in zip(leads, shots, strict=True) for x in pair])
    shot = camera(data, timeline, len(leads[0]) + cut if cut else 0)
    stage, light = author(data, timeline, shot, folder)
    fine = int(np.ceil(np.sqrt(spp / PASS)))  # beyond one pass, more samples come from smaller pixels
    files, start = [], 0
    for i, (lead, shot) in enumerate(zip(leads, shots, strict=True)):
        first, end = start + len(lead), start + len(lead) + len(shot)
        out = folder / f"shot{i}"
        render_usd(
            stage, out, start=start, end=end - 1, fps=RATE, resolution=(width * fine, width * 9 // 16 * fine),
            samples=int(np.ceil(spp / fine**2)), max_bounces=8, denoise=True, path_tracing_caches=False,
            texture_streaming=False, python=python, write_png=True, environment=light, studio_lights=False,
            background_color=None,
        )
        files += [out / "rgb" / f"{j:06d}.png" for j in range(first, end)]
        start = end
    movie = encode_frames(develop(files, fine), folder / "screen.mp4", RATE)
    if selection is None and cut and str(data["mode"]) == "break":
        from .sound import mix

        return mix(movie, data, frames, cut)
    return movie


def shoot(data, folder, python, width=1920, spp=24, selection=None):
    """Film the record into ``folder``. ``selection`` picks (samples, cut) instead of the whole edit."""
    return film(data, folder, python, width, spp, selection, compose)
