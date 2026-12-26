"""Render-only teaching laboratory around the recorded pour: one USD environment layer with its own lights.

A black epoxy island bench, white bench liner under the two glasses, a reagent rack, small instruments and
glassware, and the far side of the room. Nothing here is simulated. The bench surface stays at z = 0, where the
recorded contacts put the glasses; everything else stands clear of the robot. All maps are procedural except the
plaster wall and the garden outside the window, which come from ``data/runtime/sets/home_rooms``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from pxr import Sdf, UsdGeom, UsdLux
from scipy.ndimage import gaussian_filter

from litchisim.render.finish import save_map
from litchisim.render.ovrtx.film import area_light, new_stage
from litchisim.render.ovrtx.solids import Part, lathe, smoothstep

from .film_kit import Builder, blurred, curved_card, enlarged, fillet, font, grain, noise, rotation, save_normals, sheet

ROOMS = Path(__file__).resolve().parents[3] / "data/runtime/sets/home_rooms"
LINER_X, LINER_Y, LINER_TURN = (0.035, 0.585), (-0.212, 0.52), rotation("z", -2.2)
COLUMN = (0.505, -0.012)  # the stirrer's vertical stage
METER, METER_TURN = (0.487, -0.196, 0.0025), rotation("z", -9)
FLOOR, CEILING = -0.90, 1.85
BACK = 4.2


def build(path: Path) -> None:
    stage = new_stage(path)
    b = Builder(stage, "/World/Laboratory", path.parent / "lab")
    for piece in (looks, room, fume_hood, bench, liner, bench_top, rack, stirrer_stand, meter, lights):
        piece(b)
    stage.GetRootLayer().Save()


# ---------------------------------------------------------------- maps and looks


def bench_maps(maps):
    """Epoxy resin after years of use: dust, wiped streaks, hairline scratches, dried water rings."""
    rng = np.random.default_rng(5)
    n = 4096  # 1.6 m
    broad = noise(rng, (n, n), 5, 4)
    grain(rng, (220, 220))  # keeps the scratches of the approved film in place
    wipe = enlarged(grain(rng, (420, 12)), (n, n))
    scratches, rings = Image.new("L", (n, n), 0), Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(scratches)
    for _ in range(420):
        x, y = rng.integers(0, n, 2)
        angle, length = rng.normal(0.1, 0.5) if rng.random() < 0.7 else rng.uniform(0, np.pi), rng.uniform(20, 380)
        draw.line((x, y, x + length * np.cos(angle), y + length * np.sin(angle)), fill=int(rng.integers(30, 120)), width=1)
    draw = ImageDraw.Draw(rings)
    for _ in range(26):
        x, y, r = *rng.integers(0, n, 2), rng.uniform(60, 130)
        start = rng.uniform(0, 360)
        draw.arc((x - r, y - r, x + r, y + r), start, start + rng.uniform(120, 340), fill=int(rng.integers(40, 130)),
                 width=int(rng.integers(3, 8)))
    for _ in range(90):
        x, y, r = *rng.integers(0, n, 2), rng.uniform(4, 22)
        draw.ellipse((x - r, y - r * rng.uniform(0.7, 1), x + r, y + r), outline=int(rng.integers(40, 120)), width=2)
    scratches, rings = blurred(scratches, 0.6), blurred(rings, 1.6)
    dust = (rng.random((n, n)) > 0.9985).astype(np.float32) * rng.random((n, n))
    dust = blurred(Image.fromarray(np.uint8(255 * dust)), 0.7)
    speck = grain(rng, (n, n))
    tone = 0.215 + 0.018 * broad + 0.010 * speck + 0.10 * scratches + 0.14 * rings + 0.5 * dust + 0.008 * wipe / 3
    rough = 0.36 + 0.07 * broad + 0.03 * wipe / 3 + 0.22 * rings + 0.15 * scratches + 0.02 * speck
    height = 0.5 * speck + 3.0 * enlarged(grain(rng, (512, 512)), (n, n)) - 3 * scratches
    return dict(albedo=save_map(maps / "bench_c.png", tone[..., None] * np.array([0.985, 1.0, 1.02], np.float32)),
                rough_map=save_map(maps / "bench_r.png", rough),
                normal=save_normals(maps / "bench_n.png", height, 0.018))


def liner_maps(maps):
    """Absorbent liner: fibrous face, handling creases, dried and fresh drops, pencilled stations for the glasses."""
    rng = np.random.default_rng(12)
    (x0, x1), (y0, y1) = LINER_X, LINER_Y
    w, h = int((x1 - x0) * 4600), int((y1 - y0) * 4600)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fibre = grain(rng, (h, w))
    pulp = gaussian_filter(grain(rng, (h, w)), 5) * 16  # 1 mm cockle of the wadding beneath
    broad = noise(rng, (h, w), 6, 3)
    crease = Image.new("F", (w, h), 0.0)
    draw = ImageDraw.Draw(crease)
    for x in (w * 0.335, w * 0.67):  # the two folds of a packed sheet
        draw.line((x, 0, x + 6, h), fill=1.0, width=5)
    draw.line((0, h * 0.51, w, h * 0.505), fill=-1.0, width=5)
    for _ in range(9):
        points = [(rng.uniform(0, w), rng.uniform(0, h))]
        for _ in range(4):
            points.append((points[-1][0] + rng.normal(0, 90), points[-1][1] + rng.normal(0, 90)))
        draw.line(points, fill=float(rng.uniform(-0.5, 0.5)), width=3)
    crease = gaussian_filter(np.asarray(crease), 5)
    color = np.array([0.900, 0.898, 0.892]) + (0.008 * fibre + 0.012 * broad + 0.004 * pulp)[..., None]

    def blot(u, v, r, waves):
        """Distance from the centre of a ragged drop, 1 at its edge. ``waves`` holds (amplitude, count, phase)."""
        dx, dy = xx - u * w, yy - (1 - v) * h
        angle = np.arctan2(dy, dx)
        return np.hypot(dx, dy) / (r * (1 + sum(a * np.sin(k * angle + phase) for a, k, phase in waves)))

    # faint dried drops of dye, all outside the footprint of the glasses
    blue, red, violet = (0.63, 0.70, 0.93), (0.95, 0.66, 0.70), (0.80, 0.70, 0.90)
    for u, v, r, tint in ((0.80, 0.30, 34, blue), (0.835, 0.335, 12, blue), (0.15, 0.17, 17, red), (0.21, 0.135, 8, red),
                          (0.665, 0.10, 21, violet), (0.64, 0.145, 7, violet)):
        q = blot(u, v, r, ((0.10, 2, 9 * u), (0.06, 3, 31 * v), (0.035, 7, 50 * u), (0.02, 13, 70 * v)))
        amount = np.clip((1 - q) * 9, 0, 1) * (0.30 + 0.70 * np.clip(q, 0, 1) ** 9)
        color *= 1 - amount[..., None] * (1 - np.array(tint, np.float32))
    # pencilled outlines where the two glasses are set down
    centre = np.array([x0 + x1, y0 + y1]) / 2
    for station in ((0.25, -0.10), (0.354, -0.10)):
        px, py = LINER_TURN[:2, :2].T @ (station - centre) + centre
        dx, dy = (xx / w * (x1 - x0) + x0 - px) * 1e3, ((1 - yy / h) * (y1 - y0) + y0 - py) * 1e3
        rim = np.hypot(dx, dy) - 28.4 - 0.35 * np.sin(2 * np.arctan2(dy, dx) + 30 * station[0])
        line = np.exp(-((rim / 0.22) ** 2))
        for across, along in ((dx, dy), (dy, dx)):
            line = np.maximum(line, np.exp(-((across / 0.2) ** 2)) * (np.abs(np.abs(along) - 31.5) < 3.2))
        color -= (0.42 * line * (0.75 + 0.25 * np.clip(fibre, -1, 1)))[..., None]
    # water spilt today: damp, slightly grey, with a soft tide line
    for u, v, r in ((0.185, 0.165, 62), (0.235, 0.118, 21), (0.500, 0.060, 30), (0.130, 0.300, 14)):
        q = blot(u, v, r, ((0.13, 2, 9 * u), (0.07, 3, 40 * v), (0.03, 8, 60 * u)))
        color *= (1 - 0.085 * np.clip((1 - q) * 7, 0, 1) - 0.055 * np.exp(-(((q - 0.96) / 0.045) ** 2)))[..., None]
    ring = np.abs(np.hypot(xx - 0.77 * w, yy - 0.62 * h) - 125)
    color -= 0.045 * np.exp(-((ring / 3.0) ** 2))[..., None]
    return dict(albedo=save_map(maps / "liner_c.png", color),
                normal=save_normals(maps / "liner_n.png", 0.9 * pulp + 0.22 * fibre + 15 * crease, 0.16))


def monitor_map(path):
    """Chromatography software, far out of focus."""
    image = Image.new("RGB", (820, 500), (214, 219, 224))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 820, 34), fill=(58, 82, 112))
    draw.rectangle((0, 34, 170, 500), fill=(190, 198, 206))
    draw.rectangle((200, 60, 796, 330), fill=(250, 250, 250))
    for peak, height in ((306, 80), (390, 196), (485, 127), (602, 58), (664, 104)):
        draw.line([(peak - 14, 312), (peak, 312 - height), (peak + 14, 312)], fill=(30, 70, 150), width=4)
    image.save(path)
    return path


def looks(b):
    b.finish_maps()
    b.pbr("epoxy", **bench_maps(b.maps), bump_factor=0.6)
    b.pbr("liner", rough=0.86, **liner_maps(b.maps), bump_factor=1.6, specular_level=0.25)
    plaster = {key: ROOMS / f"textures/painted_plaster_wall/painted_plaster_wall_{suffix}_2k.jpg"
               for key, suffix in (("albedo", "diff"), ("rough_map", "rough"), ("normal", "nor_gl"))}
    b.pbr("plaster", **plaster, albedo_brightness=1.35, albedo_desaturation=0.7)
    for name, color, rough in (
        ("white", (0.80, 0.80, 0.78), 0.42), ("laminate", (0.74, 0.75, 0.74), 0.38), ("grey", (0.42, 0.44, 0.45), 0.45),
        ("dark", (0.045, 0.048, 0.053), 0.42), ("rubber", (0.028, 0.028, 0.03), 0.72), ("hdpe", (0.80, 0.81, 0.78), 0.40),
        ("capblue", (0.025, 0.12, 0.42), 0.36), ("capblack", (0.03, 0.03, 0.033), 0.4), ("teal", (0.06, 0.36, 0.38), 0.55),
        ("card", (0.83, 0.83, 0.80), 0.75), ("floor", (0.44, 0.46, 0.47), 0.35), ("ceiling", (0.82, 0.82, 0.80), 0.9),
        ("tape", (0.70, 0.66, 0.42), 0.6), ("yellow", (0.75, 0.50, 0.04), 0.4), ("baffle", (0.70, 0.72, 0.72), 0.5),
        ("kraft", (0.40, 0.27, 0.16), 0.8), ("cover", (0.075, 0.085, 0.10), 0.55), ("wood", (0.46, 0.33, 0.20), 0.55),
    ):
        b.pbr(name, color, rough)
    b.pbr("steel", (0.62, 0.63, 0.64), 0.28, 1.0)
    b.pbr("alloy", (0.66, 0.67, 0.68), 0.36, 1.0)
    moulded = b.maps / "moulded_n.png"
    b.pbr("anodised", (0.70, 0.71, 0.72), 0.38, 0.9, normal=moulded, tile=0.10, bump_factor=0.3)
    b.pbr("instrument", (0.69, 0.70, 0.68), 0.46, normal=moulded, tile=0.06, bump_factor=0.6)
    b.pbr("screen", (0.02, 0.02, 0.02), 0.3, enable_emission=True, emissive_color=(1.0, 1.0, 1.0), emissive_intensity=900,
          emissive_color_texture=monitor_map(b.maps / "screen.png"))
    b.glass("clear", tint=(0.985, 0.995, 0.99))
    b.glass("pane", tint=(0.96, 0.985, 0.975))
    b.glass("amber", tint=(0.62, 0.27, 0.05))
    b.glass("liquid", 1.333, (0.97, 0.985, 0.98))


# ---------------------------------------------------------------- glassware and small things


def vessel(outline, wall, base):
    """Closed shell from an outer (r, z) outline, a wall thickness and the height of its inner floor."""
    outline = np.asarray(outline, float)
    inner = [(max(r - wall, 0.0008), z) for r, z in outline[outline[:, 1] > base + 0.003]][::-1]
    rim, top = outline[-1, 0], outline[-1, 1] + 0.35 * wall
    return [(0, outline[0, 1]), *outline, (rim - 0.3 * wall, top), (rim - 0.7 * wall, top), *inner,
            (max(inner[-1][0] - 0.003, 0.001), base), (0, base)]


def reagent(b, path, at, size, kind, seed):
    """A labelled bottle: white polymer, or glass with some liquid left."""
    radius, shoulder, neck, top = 0.040 * size, 0.098 * size, 0.0155 * size, 0.158 * size
    outline = fillet([(0.2 * radius, 0), (0.90 * radius, 0), (radius, 0.002), (radius, shoulder),
                      (neck, shoulder + 0.56 * radius), (neck, top)], [0, 0, 0.004, 0.6 * radius, 0.45 * radius, 0], 7)[1:]
    if kind == "hdpe":
        b.mesh(path + "/Body", lathe([(0, 0), *outline, (0, top)], 72), "hdpe", at=at)
    else:
        b.mesh(path + "/Body", lathe(vessel(outline, 0.0022, 0.004), 72), kind, at=at)
        fill = [(r - 0.0020, max(z, 0.0038)) for r, z in outline if z < (0.055 + 0.011 * (seed % 4)) * size]
        liquid = "amber" if kind == "amber" else "liquid"
        b.mesh(path + "/Fill", lathe([(0, 0.0038), *fill, (0, fill[-1][1])], 72), liquid, at=at)
    cap = "white" if kind == "hdpe" else ("capblack", "capblue", "white")[seed % 3]
    b.cylinder(path + "/Cap", np.add(at, (0, 0, 0.166 * size)), 0.0195 * size, 0.026 * size, cap, edge=0.0016)
    name, grade = (("ETHANOL", "70 % v/v"), ("NaCl", "0.9 % w/v"), ("ACETONE", "tech. grade"), ("BUFFER", "pH 7.4"),
                   ("GLYCEROL", "50 % v/v"), ("CITRIC ACID", "1 M"))[seed % 6]
    b.label(f"reagent{seed}", (512, 420), [(36, 110, name, 72), (36, 205, grade, 46),
                                           (36, 300, f"lot {2207 + 31 * seed}   opened 12/{3 + seed}", 30)],
            band=((0.72, 0.55, 0.12), (0.30, 0.42, 0.55), (0.35, 0.50, 0.33))[seed % 3])
    facing = -np.pi / 2 + 0.25 * ((seed * 7) % 5 - 2)
    tag = curved_card(0.0403 * size, 0.022 * size, 0.083 * size, 0.072 * size, facing)
    b.mesh(path + "/Tag", tag, f"reagent{seed}", at=at, crease=80)


def beaker(b, path, at, radius, height, fill=None):
    outline = fillet([(0, 0), (radius, 0), (radius, height - 0.003), (radius + 0.0022, height)], [0, 0.005, 0.003, 0], 6)[1:]
    b.mesh(path + "/Glass", lathe(vessel(outline, 0.0014, 0.0018)), "clear", at=at)
    if fill:
        r = radius - 0.0012
        water = fillet([(0, 0.0016), (r, 0.0016), (r, fill), (0, fill)], [0, 0.004, 0.0005, 0], 6)
        b.mesh(path + "/Water", lathe(water), "liquid", at=at)


def wash_bottle(b, path, at):
    body = fillet([(0, 0), (0.033, 0), (0.033, 0.112), (0.013, 0.138), (0.013, 0.150), (0, 0.150)],
                  [0, 0.004, 0.018, 0.008, 0.001, 0], 8)
    b.mesh(path + "/Body", lathe(body), "hdpe", at=at)
    b.cylinder(path + "/Cap", np.add(at, (0, 0, 0.157)), 0.0165, 0.018, "white", edge=0.002)
    spout = np.array([(0, 0, 0.165), (0, 0, 0.185), (0.012, 0, 0.197), (0.045, 0, 0.188), (0.080, 0, 0.160)])
    b.cable(path + "/Spout", spout @ rotation("z", 200).T + at, 0.0027, "hdpe")
    b.label("wash", (512, 400), [(50, 110, "DI WATER", 88), (50, 250, "type II", 60)], band=(0.15, 0.36, 0.62))
    b.mesh(path + "/Tag", curved_card(0.0332, 0.03, 0.085, 0.058, -np.pi / 2), "wash", at=at, crease=80)


def measuring_cylinder(b, path, at):
    outline = fillet([(0, 0.006), (0.0135, 0.006), (0.0135, 0.2), (0.0155, 0.204)], [0, 0.003, 0.002, 0], 5)[1:]
    b.mesh(path + "/Glass", lathe(vessel(outline, 0.0013, 0.0085), 72), "clear", at=at)
    foot = fillet([(0, 0), (0.030, 0), (0.030, 0.005), (0.014, 0.0075), (0, 0.0075)], 0.0012, 4)
    b.mesh(path + "/Foot", lathe(foot, 6), "white", at=at, crease=20)


def tube_rack(b, path, at):
    for i, z in enumerate((0.006, 0.048)):
        b.box(f"{path}/Shelf{i}", at + (-0.085, -0.032, z), at + (0.085, 0.032, z + 0.0045), "white", 0.001)
    for i, x in enumerate((-0.085, 0.0805)):
        b.box(f"{path}/End{i}", at + (x, -0.032, 0), at + (x + 0.0045, 0.032, 0.056), "white", 0.001)
    rng = np.random.default_rng(8)
    outline = fillet([(0, 0), (0.0075, 0), (0.0075, 0.098)], [0, 0.0072, 0], 7)
    for i, j in np.ndindex(6, 2):
        if rng.random() >= 0.2:
            p = at + ((i - 2.5) * 0.026, (j - 0.5) * 0.030, 0.0105)
            stopper = ("capblack", "teal", "white")[(i + j) % 3]
            b.mesh(f"{path}/Tube{i}{j}", lathe(vessel(outline, 0.0009, 0.0012), 40), "clear", at=p)
            b.cylinder(f"{path}/Stop{i}{j}", p + (0, 0, 0.101), 0.0083, 0.012, stopper, edge=0.001)


def hotplate(b, path, at):
    b.box(path + "/Body", at + (-0.085, -0.115, 0.010), at + (0.085, 0.085, 0.072), "instrument", 0.009)
    b.box(path + "/Ceramic", at + (-0.078, -0.070, 0.073), at + (0.078, 0.080, 0.082), "white", 0.004)
    for i, x in enumerate((-0.045, 0.045)):
        b.cylinder(f"{path}/Knob{i}", at + (x, -0.122, 0.038), 0.014, 0.018, "dark", axis="y", edge=0.002)
    b.box(path + "/Panel", at + (-0.018, -0.1162, 0.028), at + (0.018, -0.1148, 0.050), "dark", 0.0006)
    for i, (x, y) in enumerate(((-0.07, -0.10), (0.07, -0.10), (-0.07, 0.07), (0.07, 0.07))):
        b.cylinder(f"{path}/Foot{i}", at + (x, y, 0.005), 0.009, 0.010, "rubber")
    beaker(b, path + "/Beaker", at + (0.0, 0.005, 0.0822), 0.045, 0.118, 0.052)


def carton(b, path, lo, hi, degrees, look):
    """A card box with a printed face on the camera side (-y)."""
    turn, centre = rotation("z", degrees), np.add(lo, hi) / 2
    b.box(path, lo, hi, "card", 0.0012, turn=turn)
    x, y, z = np.subtract(hi, lo) / 2 - (0.002, -0.0002, 0.002)
    b.quad(path + "Face", [(-x, -y, -z), (x, -y, -z), (x, -y, z), (-x, -y, z)] @ turn.T + centre, look)


# ---------------------------------------------------------------- the working bench


def bench(b):
    b.box("Bench/Top", (-1.35, -0.46, -0.0260), (1.65, 1.10, -0.0007), "epoxy", 0.004, tile=1.6)
    b.box("Bench/Apron", (-1.30, -0.40, -0.14), (1.60, 1.04, -0.027), "laminate", 0.002)
    b.box("Bench/Cabinets", (-1.30, -0.36, FLOOR + 0.1), (1.60, 1.00, -0.14), "laminate", 0.002)


def liner(b):
    """A sheet with real thickness, turned slightly against the bench, one corner lifting."""
    (x0, x1), (y0, y1) = LINER_X, LINER_Y
    u, w = np.meshgrid(np.linspace(0, 1, 180), np.linspace(0, 1, 230))
    x, y = x0 + u * (x1 - x0), y0 + w * (y1 - y0)
    lift = 0.0110 * np.clip(1 - np.hypot((x - x0) / 0.110, (y - y0) / 0.095), 0, 1) ** 2
    lift += 0.0018 * np.clip(1 - np.hypot((x - x1) / 0.10, (y - y0) / 0.06), 0, 1) ** 2
    # it was folded and handled: ridges at the folds and a shallow wave, dying out where things stand on it
    wave = 0.0007 * (1 + np.sin(21 * x + 9 * y + 0.6) * np.sin(17 * y - 8 * x + 1.1))
    for fold, height in ((u - 0.335, 0.0016), (u - 0.67, 0.0012), (w - 0.507, 0.0017)):
        wave += height * np.clip(1 - np.abs(fold) / 0.05, 0, 1) ** 1.6
    tapes = ((x1 - 0.01, y0 + 0.012, 38), (x1 - 0.004, 0.31, 4), (x0 + 0.006, 0.17, -5))  # x, y, degrees
    glasses, probe_lead = ((0.25, -0.10, 0.034), (0.354, -0.10, 0.034)), (0.425, -0.16, 0.050)
    loaded = (*glasses, probe_lead, (*METER[:2], 0.062), (COLUMN[0] + 0.035, COLUMN[1], 0.085),
              *((px, py, 0.035) for px, py, _ in tapes))
    lift += wave * smoothstep(np.min([(np.hypot(x - px, y - py) - r) / 0.055 for px, py, r in loaded], 0))
    centre = np.array([x0 + x1, y0 + y1, 0]) / 2
    x, y, z, u, w = (np.pad(k, 1, mode="edge") for k in (x, y, lift - 0.0001, u, w))
    z[[0, -1]] -= 0.0006  # the outermost ring of points is the cut edge
    z[1:-1, [0, -1]] -= 0.0006
    paper = sheet(np.dstack([x, y, z]) - centre, np.dstack([u, w]))
    b.mesh("Bench/Liner", paper, "liner", at=centre, turn=LINER_TURN, crease=60)
    for i, (px, py, degrees) in enumerate(tapes):
        at, half = LINER_TURN @ ((px, py, 0) - centre) + centre + (0, 0, 0.00018), np.array([0.031, 0.0095, 0.00008])
        b.box(f"Bench/Tape{i}", at - half, at + half, "tape", 0.00005, turn=rotation("z", degrees))


def bench_top(b):
    """Things people leave on a bench."""
    b.label("wipes", (1280, 520), [(60, 350, "low-lint wipers", 70), (62, 440, "11 x 21 cm   280 sheets", 34)], 0.6,
            ink=(0.35, 0.47, 0.50))
    carton(b, "Top/Wipes", (0.290, 0.555, 0.0), (0.535, 0.675, 0.104), -4, "wipes")
    u, w = np.meshgrid(np.linspace(-1, 1, 34), np.linspace(0, 1, 26))
    fold = 0.012 * np.sin(5 * u + 2 * w) + 0.007 * np.sin(11 * u - 3 * w + 1)
    ruffle = 0.0012 * grain(np.random.default_rng(3), u.shape) * w
    wipe = np.dstack([0.012 * u + 0.055 * u * w, fold * (0.2 + w) + 0.02 * w**2, 0.075 * w * (1 - 0.35 * u**2) + ruffle])
    b.mesh("Top/WipeSheet", sheet(wipe, np.dstack([u, w])), "card", at=(0.412, 0.615, 0.100), crease=80)
    b.label("gloves", (1024, 512), [(60, 130, "NITRILE", 150), (60, 300, "examination gloves", 72),
                                    (60, 400, "powder free   M   100 pcs", 50)],
            paper=(0.80, 0.86, 0.90), band=(0.12, 0.28, 0.45))
    carton(b, "Top/Gloves", (-0.50, 0.66, 0.0), (-0.26, 0.78, 0.078), -8, "gloves")
    wash_bottle(b, "Top/Wash", (0.205, 0.70, 0.0))
    beaker(b, "Top/BeakerA", (0.69, 0.40, 0.0), 0.037, 0.098, 0.035)
    beaker(b, "Top/BeakerB", (0.775, 0.335, 0.0), 0.0265, 0.072)
    hotplate(b, "Top/Hotplate", np.array([0.80, 0.70, 0.0]))
    measuring_cylinder(b, "Top/Cylinder", (0.632, 0.60, 0.0))
    tube_rack(b, "Top/Tubes", np.array([0.035, 0.80, 0.0]))
    reagent(b, "Top/Bottle0", (-0.14, 0.86, 0.0), 1.0, "amber", 0)
    reagent(b, "Top/Bottle1", (-0.06, 0.90, 0.0), 0.82, "hdpe", 1)
    reagent(b, "Top/Bottle2", (1.02, 0.80, 0.0), 1.05, "amber", 2)
    reagent(b, "Top/Bottle3", (1.12, 0.86, 0.0), 0.9, "clear", 3)
    reagent(b, "Top/Bottle4", (0.585, 0.90, 0.0), 0.95, "hdpe", 4)
    reagent(b, "Top/Bottle5", (1.23, 0.78, 0.0), 0.85, "hdpe", 5)
    # a closed notebook on the bare epoxy at the camera's left
    turn, pivot = rotation("z", 9), (-0.175, 0.0125, 0.006)
    b.box("Top/Notebook", (-0.265, -0.115, -0.0007), (-0.085, 0.140, 0.0128), "cover", 0.002, turn=turn)
    b.box("Top/Pages", (-0.262, -0.1165, 0.0012), (-0.0835, 0.137, 0.0110), "card", 0.0006, turn=turn, pivot=pivot)


def rack(b):
    """Reagent shelves over a service strip with outlets."""
    for i, x in enumerate((-0.98, -0.30, 0.97, 1.60)):
        b.box(f"Rack/Post{i}", (x - 0.02, 0.985, -0.001), (x + 0.02, 1.025, 1.15), "anodised", 0.003)
    for i, z in enumerate((0.415, 0.80)):
        b.box(f"Rack/Shelf{i}", (-1.05, 0.83, z), (1.66, 1.10, z + 0.020), "laminate", 0.002)
        b.cylinder(f"Rack/Rail{i}", (0.305, 0.836, z + 0.055), 0.004, 2.68, "steel", axis="x")
    b.box("Rack/Raceway", (-1.20, 1.03, 0.055), (1.64, 1.085, 0.150), "white", 0.004)
    for i, x in enumerate((-0.62, 0.10, 0.50)):
        b.box(f"Rack/Socket{i}", (x - 0.037, 1.026, 0.066), (x + 0.037, 1.031, 0.138), "card", 0.0015)
        for j, z in enumerate((0.085, 0.119)):
            b.cylinder(f"Rack/Outlet{i}_{j}", (x, 1.0255, z), 0.0155, 0.0022, "white", axis="y")
    for i, (x, z, end) in enumerate(((0.50, 0.085, (0.80, 0.80, 0.03)), (0.10, 0.119, (0.0, 1.0, 0.004)))):
        b.box(f"Rack/Plug{i}", (x - 0.014, 1.000, z - 0.013), (x + 0.014, 1.0235, z + 0.013), "dark", 0.004)
        cord = [(x, 1.0, z), (x + 0.01, 0.97, z - 0.02), (x + 0.05, 0.95, 0.006), ((x + end[0]) / 2 + 0.03, 0.93, 0.004), end]
        b.cable(f"Rack/Cord{i}", cord, 0.0032, "rubber")
    # stock on the lower shelf: out of frame, but it shades the bench and shows in the thick glass bases
    rng = np.random.default_rng(17)
    x, item = -0.93, 10
    while x < 1.52:
        kind = rng.choice(["amber", "amber", "clear", "hdpe", "box", "gap"])
        if kind == "box":
            w, h = rng.uniform(0.11, 0.16), rng.uniform(0.085, 0.12)
            look = ("teal", "card", "grey", "white")[item % 4]
            b.box(f"Rack/Box{item}", (x, 0.88, 0.4355), (x + w, 1.02, 0.4355 + h), look, 0.003)
            x += w + 0.014
        elif kind == "gap":
            x += 0.05
        else:
            size = rng.uniform(0.85, 1.25)
            at = (x + 0.042 * size, 0.93 + rng.uniform(-0.03, 0.03), 0.4352)
            reagent(b, f"Rack/Bottle{item}", at, size, kind, item)
            x += 0.084 * size + rng.uniform(0.006, 0.022)
        item += 1


# ---------------------------------------------------------------- instruments at the glasses


def stirrer_stand(b):
    """Fixed part of the stirrer's vertical stage; its carriage, rod and motor follow the record."""
    x, y = COLUMN
    b.box("Stand/Foot", (x - 0.030, y - 0.052, 0.0), (x + 0.105, y + 0.078, 0.0095), "dark", 0.002)
    for i, (dx, dy) in enumerate(((-0.02, -0.042), (0.093, -0.042), (-0.02, 0.066), (0.093, 0.066))):
        b.cylinder(f"Stand/FootScrew{i}", (x + dx, y + dy, 0.0105), 0.0042, 0.003, "steel")
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        cx, cy = x + sx * 0.0097, y + sy * 0.0097
        b.box(f"Stand/Post{i}", (cx - 0.0053, cy - 0.0053, 0.0095), (cx + 0.0053, cy + 0.0053, 0.440), "anodised", 0.0009)
    b.box("Stand/Core", (x - 0.0088, y - 0.0088, 0.0095), (x + 0.0088, y + 0.0088, 0.439), "grey", 0.0004)
    b.box("Stand/Cap", (x - 0.0155, y - 0.0155, 0.440), (x + 0.0155, y + 0.0155, 0.444), "dark", 0.001)
    # linear rail on the camera side and the drive at the top
    b.box("Stand/Rail", (x - 0.0045, y - 0.0205, 0.030), (x + 0.0045, y - 0.0150, 0.425), "steel", 0.0006)
    for i, z in enumerate(np.arange(0.045, 0.42, 0.030)):
        b.cylinder(f"Stand/RailHole{i}", (x, y - 0.0206, z), 0.0021, 0.0004, "dark", axis="y", edge=0.0001)
    b.box("Stand/Drive", (x - 0.021, y + 0.0165, 0.375), (x + 0.021, y + 0.0585, 0.437), "dark", 0.002)
    cord = [(0.012, 0.058, 0.39), (0.02, 0.085, 0.36), (0.035, 0.10, 0.20), (0.045, 0.125, 0.06), (0.062, 0.165, 0.008),
            (0.090, 0.23, 0.0026), (0.100, 0.36, 0.0026), (0.074, 0.56, 0.0026), (0.085, 0.80, 0.0026), (0.10, 0.98, 0.0026)]
    b.cable("Stand/DriveCord", np.add(cord, (x, y, 0)), 0.0026, "rubber")


# half width and half depth of the thermometer's case, height of its nose and of the flat top behind the sloped face
CASE_X, CASE_Y, CASE_LOW, CASE_HIGH = 0.046, 0.033, 0.026, 0.056
FACE_FOOT, FACE_HEAD = np.array([-CASE_Y, CASE_LOW]), np.array([CASE_Y - 0.014, CASE_HIGH])  # (y, z)


def on_meter_face(points, above):
    """World position of (x, metres up the sloped face) on the thermometer, ``above`` metres out of its surface."""
    up = (FACE_HEAD - FACE_FOOT) / np.linalg.norm(FACE_HEAD - FACE_FOOT)
    x, s = np.asarray(points, float).T
    return np.c_[x, FACE_FOOT + np.outer(s + 0.004, up) + above * np.array([-up[1], up[0]])] @ METER_TURN.T + METER


def meter(b):
    """Bench thermometer. Its digits belong to the shot, because they show the recorded temperature."""
    side = fillet([(-CASE_Y, 0), (CASE_Y, 0), (CASE_Y, CASE_HIGH), FACE_HEAD, FACE_FOOT, (-CASE_Y, 0)], 0.004)
    middle = side[:-1].mean(0)
    slices = ((-CASE_X, 0.96), (-CASE_X + 0.0012, 1), (CASE_X - 0.0012, 1), (CASE_X, 0.96))
    rings = [np.c_[np.full(len(side), x), middle + (side - middle) * scale] for x, scale in slices]
    hull = trimesh.convex.convex_hull(np.vstack(rings))
    case = Part(hull.vertices, hull.faces, None, hull.vertices[:, :2])
    b.mesh("Meter/Case", case, "instrument", at=METER, turn=METER_TURN, crease=30)
    face = Image.new("RGB", (1380, 886), (46, 50, 56))
    draw = ImageDraw.Draw(face)
    draw.rounded_rectangle((66, 62, 1314, 570), 26, fill=(21, 23, 25))
    draw.rounded_rectangle((100, 96, 1280, 540), 12, fill=(150, 163, 146))
    draw.text((122, 112), "T1", font=font(66), fill=(44, 50, 46))
    draw.text((122, 452), "K", font=font(60), fill=(44, 50, 46))
    draw.text((1118, 116), "°C", font=font(108), fill=(34, 40, 37))
    for x, text in ((190, "HOLD"), (440, "T1/T2"), (690, "REC"), (940, "ON")):
        draw.rounded_rectangle((x - 96, 648, x + 96, 760), 36, fill=(150, 70, 40) if text == "ON" else (92, 98, 104))
        draw.text((x, 704), text, font=font(44), fill=(228, 230, 228), anchor="mm")
    draw.text((1084, 668), "THERMOMETER", font=font(32), fill=(176, 180, 182))
    draw.text((1084, 712), "2 ch   type K", font=font(30), fill=(150, 154, 156))
    face.save(b.maps / "meter_face.png")
    b.pbr("meterface", rough=0.22, albedo=b.maps / "meter_face.png")
    length = np.linalg.norm(FACE_HEAD - FACE_FOOT) - 0.008
    b.quad("Meter/Face", on_meter_face([(-0.0405, 0), (0.0405, 0), (0.0405, length), (-0.0405, length)], 0.0004), "meterface")
    for i, (dx, dy) in enumerate(((-0.036, -0.025), (0.036, -0.025), (-0.036, 0.025), (0.036, 0.025))):
        b.cylinder(f"Meter/Foot{i}", METER_TURN @ (dx, dy, -0.0012) + METER, 0.005, 0.0026, "rubber")
    plug = METER_TURN @ (-0.046, 0.008, 0.0140) + METER
    b.box("Meter/Plug", plug - (0.010, 0.006, 0.0045), plug + (0.004, 0.006, 0.0045), "yellow", 0.0012, turn=METER_TURN)


# ---------------------------------------------------------------- the room


def wall_with_window(b, path, place, span, window):
    """A wall with one opening (u0, u1, z0, z1); ``place`` turns (u, depth 0..1, z) into world coordinates."""
    u0, u1, z0, z1 = window
    around = ((span[0], u0, FLOOR, CEILING), (u1, span[1], FLOOR, CEILING), (u0, u1, FLOOR, z0), (u0, u1, z1, CEILING))
    for i, (a0, a1, b0, b1) in enumerate(around):
        b.box(f"{path}{i}", place(a0, 0, b0), place(a1, 1, b1), "plaster", 0.0005, tile=2.4)


def room(b):
    b.box("Room/Floor", (-3.2, -3.0, FLOOR - 0.05), (3.6, BACK + 0.1, FLOOR), "floor", 0.001)
    b.box("Room/Ceiling", (-3.2, -3.0, CEILING), (3.6, BACK + 0.1, CEILING + 0.05), "ceiling", 0.001)
    b.box("Room/Front", (-3.2, -3.05, FLOOR), (3.6, -3.0, CEILING), "plaster", 0.001, tile=2.4)
    b.box("Room/Right", (3.5, -3.0, FLOOR), (3.55, BACK, CEILING), "plaster", 0.001, tile=2.4)
    wall_with_window(b, "Room/Left", lambda u, d, z: (-2.81 + 0.06 * d, u, z), (-3.0, BACK), (-0.6, 3.3, 0.12, 1.55))
    wall_with_window(b, "Room/Back", lambda u, d, z: (u, BACK + 0.06 * d, z), (-3.2, 3.6), (-2.2, -0.62, 0.16, 1.52))
    for i, y in enumerate((-0.6, 0.70, 2.0, 3.26)):
        b.box(f"Room/MullionL{i}", (-2.81, y, 0.12), (-2.75, y + 0.045, 1.55), "white", 0.004)
    for i, z in enumerate((0.12, 1.02, 1.51)):
        b.box(f"Room/TransomL{i}", (-2.81, -0.6, z), (-2.75, 3.3, z + 0.045), "white", 0.004)
    for i, x in enumerate((-2.2, -1.43, -0.665)):
        b.box(f"Room/MullionB{i}", (x, BACK, 0.16), (x + 0.045, BACK + 0.06, 1.52), "white", 0.004)
    for i, z in enumerate((0.16, 1.02, 1.475)):
        b.box(f"Room/TransomB{i}", (-2.2, BACK, z), (-0.62, BACK + 0.06, z + 0.045), "white", 0.004)
    b.box("Room/SillB", (-2.26, BACK - 0.11, 0.135), (-0.56, BACK, 0.16), "white", 0.004)
    # counters along the back wall with their own clutter
    b.box("Room/CounterTop", (-2.7, 3.50, -0.035), (0.58, BACK, 0.0), "dark", 0.004)
    b.box("Room/CounterBody", (-2.7, 3.55, FLOOR + 0.08), (0.58, BACK, -0.035), "laminate", 0.002)
    for i, x in enumerate(np.arange(-2.7, 0.5, 0.6)):
        b.box(f"Room/Door{i}", (x + 0.006, 3.535, FLOOR + 0.11), (x + 0.594, 3.551, -0.20), "white", 0.003)
        b.box(f"Room/Drawer{i}", (x + 0.006, 3.535, -0.19), (x + 0.594, 3.551, -0.045), "white", 0.003)
        b.cylinder(f"Room/Pull{i}", (x + 0.3, 3.52, -0.115), 0.005, 0.13, "steel", axis="x")
    for i, x in enumerate((-0.50, 0.03)):
        b.box(f"Room/WallUnit{i}", (x, 3.86, 0.66), (x + 0.50, BACK, 1.45), "white", 0.004)
    b.box("Room/Centrifuge", (-0.42, 3.62, 0.0), (-0.06, 4.02, 0.27), "instrument", 0.03)
    b.box("Room/CentrifugePanel", (-0.39, 3.612, 0.04), (-0.09, 3.622, 0.10), "dark", 0.004)
    b.box("Room/Monitor", (0.06, 3.80, 0.13), (0.50, 3.835, 0.41), "dark", 0.006)
    b.quad("Room/Screen", [(0.075, 3.798, 0.145), (0.485, 3.798, 0.145), (0.485, 3.798, 0.395), (0.075, 3.798, 0.395)], "screen")
    b.box("Room/MonitorStem", (0.25, 3.83, 0.0), (0.31, 3.86, 0.2), "dark", 0.004)
    b.box("Room/Carton", (-0.95, 3.70, 0.0), (-0.60, 4.0, 0.20), "kraft", 0.003)
    b.box("Room/CartonTape", (-0.80, 3.697, 0.10), (-0.745, 4.0, 0.2015), "tape", 0.0005)
    b.box("Room/CartonLabel", (-0.925, 3.6975, 0.055), (-0.83, 3.70, 0.125), "card", 0.0005)
    bottles = ((-1.95, 1.5, "amber"), (-1.80, 1.3, "amber"), (-1.25, 1.4, "clear"), (-1.10, 1.5, "hdpe"))
    for i, (x, size, kind) in enumerate(bottles):
        reagent(b, f"Room/Bottle{i}", (x, 3.80, 0.0), size, kind, 40 + i)
    b.box("Room/NoticeBoard", (2.62, BACK - 0.02, 0.35), (3.35, BACK, 1.0), "wood", 0.004)
    for i, (x, z, w, h) in enumerate(((2.70, 0.66, 0.21, 0.28), (2.95, 0.60, 0.21, 0.30), (3.12, 0.45, 0.15, 0.2))):
        b.box(f"Room/Notice{i}", (x, BACK - 0.024, z), (x + w, BACK - 0.021, z + h), ("card", "yellow", "white")[i], 0.0005)


def fume_hood(b):
    x0, x1, y0 = 0.72, 2.42, 3.32
    left, right = x0 + 0.11, x1 - 0.11
    b.box("Hood/Base", (x0, y0 + 0.04, FLOOR + 0.02), (x1, BACK, -0.05), "laminate", 0.004)
    b.box("Hood/Deck", (x0 - 0.01, y0 - 0.02, -0.05), (x1 + 0.01, BACK, -0.005), "grey", 0.006)
    b.box("Hood/Left", (x0, y0, -0.005), (left, BACK, 1.50), "white", 0.006)
    b.box("Hood/Right", (right, y0, -0.005), (x1, BACK, 1.50), "white", 0.006)
    b.box("Hood/Head", (x0, y0, 1.02), (x1, BACK, 1.72), "white", 0.006)
    b.box("Hood/Baffle", (left, BACK - 0.10, 0.0), (right, BACK - 0.08, 1.02), "baffle", 0.003)
    b.box("Hood/BaffleGap", (left, BACK - 0.103, 0.30), (right, BACK - 0.0995, 0.325), "dark", 0.001)
    b.box("Hood/Sash", (left, y0 + 0.055, 0.36), (right, y0 + 0.062, 1.04), "pane", 0.001)
    for i, (z0, z1) in enumerate(((0.335, 0.375), (0.98, 1.03))):
        b.box(f"Hood/SashBar{i}", (left, y0 + 0.045, z0), (right, y0 + 0.072, z1), "alloy", 0.004)
    for i, (x, size, kind) in enumerate(((0.98, 1.7, "amber"), (1.15, 1.6, "amber"), (1.62, 1.7, "clear"), (1.95, 1.5, "hdpe"))):
        reagent(b, f"Hood/Bottle{i}", (x, 3.82, -0.004), size, kind, 50 + i)
    beaker(b, "Hood/Beaker", (1.38, 3.72, -0.004), 0.06, 0.16, 0.06)


def lights(b):
    # Thick dyed water in a thick glass: let light cross every wall, and let it reach the bench as coloured patches.
    # The renderer's defaults stop after 6 refractions and clip each sample far below the brightness of a window.
    camera = b.stage.OverridePrim("/Render/Camera")
    camera.CreateAttribute("omni:rtx:pt:limits:maxGlossyBounces", Sdf.ValueTypeNames.UInt, custom=False).Set(14)
    for name in ("maxUnexposedIntensityPerSample", "maxUnexposedIntensityPerSampleDiffuse", "maxPerEmissiveUnexposedIntensity"):
        camera.CreateAttribute(f"omni:rtx:pt:fireflyFilter:{name}", Sdf.ValueTypeNames.Float, custom=False).Set(40000.0)
    root = f"{b.root}/Lights"
    sky = UsdLux.DomeLight.Define(b.stage, f"{root}/Sky")
    sky.CreateTextureFileAttr(f"{ROOMS}/hdri/residential_garden_2k.hdr")
    sky.CreateTextureFormatAttr("latlong")
    sky.CreateIntensityAttr(1900.0)
    UsdGeom.Xformable(sky).AddRotateZOp().Set(60.0)

    def panel(name, size, eye, target, intensity, color, **options):
        area_light(b.stage, f"{root}/{name}", size, eye, target, intensity, color, **{"visible": True, **options})

    # daylight enters through the left windows (the key) and the back window (a rim from behind)
    panel("WindowLeft", (0.90, 1.70), (-2.835, 1.50, 1.10), (0, 1.50, 1.10), 62000, (0.90, 0.96, 1.0), up=(0, 1, 0))
    panel("WindowBack", (1.55, 1.34), (-1.41, BACK - 0.02, 0.84), (-1.41, 0, 0.84), 6500, (0.93, 0.97, 1.0),
          visible=False, up=(0, 0, -1))
    for i, (x, y) in enumerate(((-0.75, -0.35), (1.15, -0.35), (-0.75, 2.35), (1.15, 2.35))):
        panel(f"Panel{i}", (1.18, 0.29), (x, y, CEILING - 0.004), (x, y, 0), 1300, (1.0, 0.94, 0.84))
    panel("HoodLamp", (1.1, 0.12), (1.57, 3.72, 1.01), (1.57, 3.72, 0), 11000, (1.0, 0.97, 0.92))
