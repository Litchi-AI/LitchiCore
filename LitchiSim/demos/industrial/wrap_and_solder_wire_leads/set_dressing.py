"""The repair shop round the cell: bench, mat, bench tools, walls, window and lights. Render only, SI metres.

Everything is static, over 5 cm from the robot's recorded sweep and seen by at least one shot or the light it shapes.
The bench top is the simulated plane z = 0; the window is on the robot's right (-y), the component drawers face the robot.
"""
from __future__ import annotations

import numpy as np
from pxr import Sdf, UsdLux

from litchisim.render.ovrtx.film import area_light
from litchisim.render.ovrtx.solids import rounded_box, unit

from .shapes import Prop, placed, rounded_outline, spline

FLOOR = -0.76
MAT_TOP = 0.0022
LAMP_HEAD, LAMP_AIM = np.array([0.83, 0.27, 0.50]), np.array([0.47, 0.0, 0.11])
SEGMENTS = dict(a=(0.5, 1.0), b=(1.0, 0.75), c=(1.0, 0.25), d=(0.5, 0.0), e=(0.0, 0.25), f=(0.0, 0.75), g=(0.5, 0.5))
DIGITS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd"}


def digits(p, text, at, height, color=(1.0, 0.16, 0.08), strength=6.0):
    """Lit seven-segment digits on a face that looks towards local -x, reading towards -y."""
    x, y, z = at
    width, bar, light = 0.52 * height, 0.11 * height, p.palette.glow(color, strength)
    for character in text:
        if character == ".":
            p.box((x - 0.0004, y - bar / 2, z - bar / 2), (x, y + bar / 2, z + bar / 2), light, 0.0002)
            y -= 2.4 * bar
            continue
        for across, up in (SEGMENTS[s] for s in DIGITS[character]):
            lies = across == 0.5
            half = np.array([width / 2 - 0.6 * bar, bar / 2] if lies else [bar / 2, height / 4 - 0.6 * bar])
            centre = np.array([y - across * width, z + up * height])
            p.box((x - 0.0004, *(centre - half)), (x, *(centre + half)), light, 0.0002)
        y -= width + 0.28 * height


# ---------------------------------------------------------------- bench objects (local: front looks towards -x)
def solder_station(p):
    p.box((0.0, -0.075, 0.008), (0.165, 0.075, 0.112), "teal", 0.010)
    p.box((-0.004, -0.069, 0.013), (0.003, 0.069, 0.106), "black", 0.0016)
    p.box((-0.006, -0.002, 0.058), (-0.002, 0.058, 0.092), "screen", 0.001)
    digits(p, "350", (-0.0062, 0.047, 0.064), 0.021)
    p.rod((-0.011, -0.036, 0.066), 0.0145, 0.016, "charcoal", (-1, 0, 0), 0.0015)
    p.box((-0.0200, -0.0368, 0.068), (-0.0188, -0.0352, 0.079), "white", 0.0002)
    for a in np.radians(np.arange(-130, 131, 26)):
        c = np.array([-0.0044, -0.036 - 0.0195 * np.sin(a), 0.066 + 0.0195 * np.cos(a)])
        p.box(c - 0.0008, c + 0.0008, "white", 0.0002)
    p.box((-0.008, 0.030, 0.026), (-0.003, 0.050, 0.044), "charcoal", 0.0015)
    p.rod((-0.010, -0.036, 0.029), 0.0095, 0.014, "zinc", (-1, 0, 0))
    p.cord([(-0.014, -0.036, 0.029), (-0.045, -0.038, 0.024), (-0.085, -0.020, 0.006), (-0.120, 0.04, 0.0045),
            (-0.09, 0.115, 0.0045), (0.02, 0.135, 0.0045)], 0.0034, "black")
    for x in (0.018, 0.148):
        for y in (-0.06, 0.06):
            p.rod((x, y, 0.004), 0.008, 0.008, "rubber")
    for i in range(9):
        p.box((0.030 + 0.013 * i, -0.0753, 0.045), (0.036 + 0.013 * i, -0.0745, 0.085), "black", 0.0003)


def iron_stand(p, rng):
    p.box((-0.045, -0.075, 0.0), (0.045, 0.085, 0.016), "charcoal", 0.005)
    a = np.linspace(0, 17 * np.pi, 420)
    axis, side, up = np.array([0, -0.80, 0.60]), np.array([1.0, 0, 0]), np.array([0, 0.60, 0.80])
    grow = np.linspace(0, 1, len(a))[:, None]
    coil = np.array([0.0, 0.020, 0.030]) + axis * 0.078 * grow + (0.0105 + 0.006 * grow) * (
        np.cos(a)[:, None] * side + np.sin(a)[:, None] * up)
    p.cable(coil, 0.0013, "zinc", 8)
    p.box((-0.006, 0.004, 0.012), (0.006, 0.022, 0.036), "charcoal", 0.002)
    z, r = rounded_outline(0.016, 0.044, 0.029, 0.003)
    p.turned(np.r_[z[:-1], 0.040, 0.026], np.r_[r[:-1], 0.0255, 0.0], "charcoal", (0, 0.052, 0))
    for _ in range(40):                                     # brass wool
        t = np.linspace(0, rng.uniform(4, 8) * np.pi, 60)
        radius = rng.uniform(0.004, 0.022)
        w = np.c_[radius * np.cos(t + rng.uniform(0, 6)), radius * np.sin(t * rng.uniform(0.9, 1.1)),
                  rng.uniform(0.034, 0.047) + 0.004 * np.sin(2.3 * t + rng.uniform(0, 6))]
        p.cable(w + [0, 0.052, 0], 0.00035, "brass", 5)


def reel(p, radius, height, thread, winding, flange):
    """A spool of wire or solder; the windings are one helix with a loose end."""
    turns = (height - 0.006) / (2 * thread)
    a = np.linspace(0, turns * 2 * np.pi, int(40 * turns))
    for z in (0.0015, height - 0.0015):
        p.rod((0, 0, z), radius + 0.007, 0.003, flange)
    p.rod((0, 0, height / 2), radius - thread, height - 0.004, winding)
    p.rod((0, 0, height / 2), 0.006, height + 0.0004, "black")
    c = np.c_[radius * np.cos(a), radius * np.sin(a), 0.003 + (height - 0.006) * a / a[-1]]
    tail = spline([c[-1], c[-1] + [0.010, 0.016, 0.002], c[-1] + [0.030, 0.022, -0.6 * height],
                   np.r_[c[-1][:2] + [0.055, 0.015], thread]], 24)[1:]
    p.cable(np.r_[c, tail], thread, winding, 8)


def multimeter(p):
    p.box((0.0, -0.045, 0.0), (0.034, 0.045, 0.178), "yellow", 0.009)
    p.box((-0.0025, -0.038, 0.008), (0.004, 0.038, 0.170), "charcoal", 0.005)
    p.box((-0.0040, -0.031, 0.118), (-0.0015, 0.031, 0.160), "lcd", 0.0015)
    digits(p, "24.1", (-0.0042, 0.024, 0.127), 0.023, (0.02, 0.025, 0.02), 1.0)
    p.rod((-0.006, 0, 0.074), 0.0195, 0.010, "black", (-1, 0, 0), 0.0015)
    p.box((-0.0135, -0.0025, 0.060), (-0.010, 0.0025, 0.092), "white", 0.0008)
    for y, color in ((-0.020, "red"), (0.0, "black"), (0.020, "black")):
        p.rod((-0.0035, y, 0.028), 0.0065, 0.004, color, (-1, 0, 0))
    for y, color, end in ((-0.020, "red", (-0.16, -0.13, 0.004)), (0.0, "black", (-0.19, -0.05, 0.004))):
        p.rod((-0.013, y, 0.028), 0.0048, 0.020, color, (-1, 0, 0))
        e = np.array(end)
        p.cord([(-0.022, y, 0.028), (-0.050, y - 0.004, 0.020), (-0.085, y + 0.03, 0.0035), (-0.10, y + 0.07, 0.0030),
                (-0.15, y + 0.045, 0.0030), e], 0.0021, color)
        p.rod(e + [-0.035, -0.012, 0.002], 0.0052, 0.075, color, (-1, -0.34, 0.0), 0.002)
        p.rod(e + [-0.078, -0.027, 0.002], 0.0011, 0.020, "zinc", (-1, -0.34, 0.0))


def bench_supply(p):
    p.box((0.0, -0.11, 0.008), (0.21, 0.11, 0.150), "ivory", 0.005)
    p.box((-0.003, -0.104, 0.014), (0.003, 0.104, 0.144), "charcoal", 0.002)
    for y, color in ((0.02, "black"), (-0.015, "led_green"), (-0.05, "red")):
        p.rod((-0.011, y, 0.030), 0.0065, 0.018, color, (-1, 0, 0), 0.001)
    for y in (-0.09, 0.09):
        p.rod((0.03, y, 0.004), 0.009, 0.008, "rubber")


def helping_hand(p):
    p.box((-0.045, -0.06, 0), (0.045, 0.06, 0.013), "charcoal", 0.004)
    p.rod((0, 0, 0.065), 0.0042, 0.105, "steel")
    p.rod((0, 0, 0.115), 0.008, 0.016, "brass")
    p.rod((0, 0, 0.115), 0.0030, 0.20, "steel", (0.12, 1, 0.05))
    for s in (-1, 1):
        e = np.array([0.012 * s, 0.099 * s, 0.115 + 0.005 * s])
        p.rod(e, 0.0055, 0.012, "brass", (0, 1, 0))
        d = np.array([-0.75, 0.10 * s, -0.35])
        for k in (-1, 1):
            p.cord([e, e + 0.018 * d + [0, 0, 0.0045 * k], e + 0.046 * d + [0, 0, 0.0005 * k]], 0.0028, "zinc", 16)
    ring = np.linspace(0, 2 * np.pi, 49)
    c = np.array([0.0, 0.03, 0.195])
    p.cord(c + 0.036 * np.c_[0.35 * np.sin(ring), np.cos(ring), np.sin(ring)], 0.0028, "black", 80)
    p.cord([(0, 0, 0.120), (0.004, 0.012, 0.145), (0.0, 0.03, 0.160)], 0.0024, "steel", 16)


def screwdriver(p):
    p.turned([0, 0.004, 0.02, 0.05, 0.075, 0.086, 0.090], [0, 0.008, 0.0105, 0.0085, 0.0100, 0.0065, 0], "yellow")
    p.rod((0, 0, 0.135), 0.0022, 0.095, "steel")


def parts_tray(p, rng):
    p.box((-0.07, -0.10, 0.0), (0.07, 0.10, 0.004), "blue", 0.002)
    for x in (-0.07, -0.024, 0.022, 0.067):
        p.box((x, -0.10, 0.002), (x + 0.003, 0.10, 0.024), "blue", 0.001)
    for y in (-0.10, -0.035, 0.03, 0.097):
        p.box((-0.07, y, 0.002), (0.07, y + 0.003, 0.024), "blue", 0.001)
    for i in range(3):
        for j in range(3):
            material = ("zinc", "brass", "red", "tinned", "black", "led_green")[rng.integers(6)]
            for _ in range(14):
                c = [-0.047 + 0.046 * i + rng.uniform(-.014, .014), -0.066 + 0.065 * j + rng.uniform(-.022, .022),
                     rng.uniform(0.006, 0.014)]
                p.rod(c, rng.uniform(0.0015, 0.003), rng.uniform(0.004, 0.011), material, rng.normal(0, 1, 3), 0.0004)


def flux_bottle(p):
    radius, h = 0.017, 0.085
    p.turned([0, 0.0, 0.004, 0.72 * h, 0.82 * h, 0.86 * h, 0.86 * h],
             [0, radius - 0.003, radius, radius, 0.45 * radius, 0.42 * radius, 0], "orange")
    p.turned([0.14 * h, 0.14 * h, 0.60 * h, 0.60 * h], [0.9 * radius, radius + 0.0003, radius + 0.0003, 0.9 * radius], "paper")
    p.turned([0.84 * h, 0.84 * h, 0.97 * h, h, h], [0, 0.5 * radius, 0.48 * radius, 0.3 * radius, 0], "white")


def mug(p):
    p.turned([0.0, 0.0, 0.003, 0.092, 0.095, 0.092, 0.008, 0.008],
             [0, 0.036, 0.039, 0.041, 0.0395, 0.038, 0.036, 0], "white")
    p.cord([(0, 0.040, 0.075), (0, 0.064, 0.070), (0, 0.066, 0.040), (0, 0.039, 0.022)], 0.0048, "white", 30)


def desk_lamp(p):
    """A spring-arm lamp clamped at the bench's far edge; ``add_lights`` gives it its light."""
    head, d = LAMP_HEAD, unit(LAMP_AIM - LAMP_HEAD)
    base, elbow = np.array([1.15, 0.34, 0.0]), np.array([1.22, 0.42, 0.42])
    joint = head - 0.055 * d
    p.box(base + [-0.03, -0.03, -0.05], base + [0.03, 0.03, 0.012], "black", 0.004)
    p.rod(base + [0, 0, 0.03], 0.010, 0.05, "black")
    start = base + [0, 0, 0.05]
    for a, b in ((start, elbow), (elbow, joint)):
        side = unit(np.cross(b - a, [0, 0, 1.0]))
        for s in (-1, 1):
            p.rod((a + b) / 2 + 0.011 * s * side, 0.0038, np.linalg.norm(b - a), "frame", b - a)
        p.rod(a, 0.010, 0.032, "black", side)
        p.rod(b, 0.010, 0.032, "black", side)
        t = np.linspace(0, 40 * np.pi, 500)[:, None]
        u = np.cross(side, unit(b - a))
        spring = 0.0045 * (np.cos(t) * side + np.sin(t) * u) + 0.013 * u
        p.cable(a + (b - a) * np.linspace(0.06, 0.36, 500)[:, None] + spring, 0.0007, "steel", 5)
    p.turned(*rounded_outline(-0.012, 0.030, 0.026, 0.012), p.palette.glow((1.0, 0.82, 0.60), 60.0), head, d)
    p.turned([-0.058, -0.058, -0.030, 0.000, 0.030, 0.030], [0, 0.024, 0.030, 0.062, 0.074, 0.0725], "enamel", head, d)
    p.turned([0.030, 0.028, -0.002, -0.030], [0.0725, 0.0722, 0.0595, 0.0], "white", head, d)


# ---------------------------------------------------------------- room
def drawer_cabinet(p, rows, cols, rng):
    """Small-parts drawers in a steel frame, fronts towards local -x, one corner at the origin."""
    pitch = 0.062, 0.043
    p.box((0.012, 0, 0), (0.15, cols * pitch[0] + 0.012, rows * pitch[1] + 0.012), "cabinet", 0.003)
    for i in range(rows):
        for j in range(cols):
            y, z = 0.008 + j * pitch[0], 0.008 + i * pitch[1]
            out = 0.012 + (rng.uniform(0.01, 0.05) if rng.random() < 0.05 else rng.uniform(-0.001, 0.0015))
            p.box((0.012 - out, y, z), (0.03, y + pitch[0] - 0.004, z + pitch[1] - 0.004), "drawer", 0.0015)
            p.box((0.004 - out, y + 0.016, z + 0.004), (0.013 - out, y + pitch[0] - 0.020, z + 0.0075), "drawer", 0.001)
            if rng.random() < 0.9:
                p.box((0.0113 - out, y + 0.008, z + 0.018), (0.013 - out, y + pitch[0] - 0.013, z + 0.030),
                      "paper" if rng.random() < 0.85 else "yellow", 0.0001)


def rack(p, rng, length):
    """Steel shelving with cartons and bins (the far side of the room), along local y, front towards +x."""
    for y in (0, length):
        for x in (0, 0.40):
            p.box((x, y - 0.015, 0), (x + 0.03, y + 0.015, 2.1), "shelf", 0.002)
    for z in (0.12, 0.60, 1.08, 1.56):
        p.box((0, -0.01, z), (0.43, length + 0.01, z + 0.03), "shelf", 0.003)
        y = 0.04
        while y < length - 0.22:
            w, h, d = rng.uniform(0.18, 0.36), rng.uniform(0.15, 0.34), rng.uniform(0.28, 0.38)
            w = min(w, length - 0.04 - y)
            material = ("card", "card", "blue", "card", "charcoal", "ivory", "red")[rng.integers(7)]
            at = 0.40 - d + rng.uniform(-.02, .01), y, z + 0.03
            q = p.child(f"load_{100 * z:.0f}_{100 * y:.0f}", placed(at, rng.uniform(-3, 3)))
            q.box((0, 0, 0), (d, w, h), material, 0.004 if material == "card" else 0.012)
            if material == "card":
                q.box((-0.0005, 0.45 * w, 0), (d + 0.0006, 0.55 * w, h + 0.0006), "tape", 0.0002)
            q.box((d, 0.10 * w, 0.35 * h), (d + 0.0012, 0.10 * w + 0.09, 0.35 * h + 0.055), "paper", 0.0002)
            y += w + rng.uniform(0.02, 0.09)


def window(p, width=1.5, height=1.15):
    """A painted frame with two casements; daylight comes from the light behind it."""
    t = 0.05
    for lo, hi in (((0, -0.03, 0), (width, 0.06, t)), ((0, -0.03, height - t), (width, 0.06, height)),
                   ((0, -0.03, 0), (t, 0.06, height)), ((width - t, -0.03, 0), (width, 0.06, height)),
                   ((width / 2 - 0.035, -0.02, 0), (width / 2 + 0.035, 0.05, height)),
                   ((0, -0.01, 0.66 * height), (width, 0.035, 0.66 * height + 0.028))):
        p.box(lo, hi, "frame", 0.004)
    p.box((-0.05, -0.02, -0.03), (width + 0.05, 0.17, 0.0), "frame", 0.006)


def add_mat(shop):
    """The bench mat, with its one map over the whole sheet (u along y, v along x)."""
    lo, hi = np.array([0.21, -0.66, 0.0]), np.array([1.02, 0.60, MAT_TOP])
    sheet = rounded_box(hi - lo, (lo + hi) / 2, 0.0008)
    shop.child("Mat").mesh(sheet._replace(uv=((sheet.v - lo) / (hi - lo))[:, [1, 0]]), "esd_mat")
    stud = shop.child("MatStud", placed((0.24, 0.57, MAT_TOP)))
    stud.rod((0, 0, 0.0016), 0.006, 0.0032, "zinc")
    stud.cord([(0.0, 0.0, 0.004), (0.004, 0.03, 0.006), (-0.01, 0.07, 0.002), (-0.05, 0.16, 0.002), (-0.10, 0.29, 0.0)],
              0.0016, "black")


def add_room(shop, rng):
    room, wall = shop.child("Room"), "painted_plaster_wall"
    room.box((-2.6, -2.1, FLOOR - 0.03), (1.62, 2.1, FLOOR), "vinyl")
    for lo, hi in (((1.58, -2.1, FLOOR), (1.62, 2.1, 2.0)), ((-2.6, 2.1, FLOOR), (1.62, 2.14, 2.0)),
                   ((-2.64, -2.1, FLOOR), (-2.6, 2.1, 2.0)),
                   # four pieces round the window
                   ((-2.6, -2.14, FLOOR), (-0.35, -2.1, 2.0)), ((1.15, -2.14, FLOOR), (1.62, -2.1, 2.0)),
                   ((-0.35, -2.14, FLOOR), (1.15, -2.1, 0.22)), ((-0.35, -2.14, 1.37), (1.15, -2.1, 2.0))):
        room.box(lo, hi, wall, tile=1.2)
    for lo, hi in (((1.565, -2.1, FLOOR), (1.58, 2.1, FLOOR + 0.09)), ((-2.6, 2.085, FLOOR), (1.58, 2.1, FLOOR + 0.09))):
        room.box(lo, hi, "frame", 0.002)
    window(shop.child("Window", placed((-0.35, -2.1, 0.22))))
    drawer_cabinet(shop.child("Drawers", placed((1.425, 0.10, 0.30))), 11, 10, rng)
    drawer_cabinet(shop.child("Drawers_2", placed((1.425, 0.755, 0.30))), 11, 8, rng)
    shop.child("Shelf", placed((1.32, -0.95, 0.24))).box((0, 0, 0), (0.26, 2.2, 0.022), "oak_veneer_01", 0.002, tile=0.8)
    rack(shop.child("NorthRack", placed((-0.62, 2.08, FLOOR), -90)), rng, 1.6)
    rack(shop.child("WestRack", placed((-2.58, 0.15, FLOOR))), rng, 1.7)
    rack(shop.child("WestRack_2", placed((-2.58, -1.95, FLOOR))), rng, 1.0)     # out of frame, but it shades the wall
    door = shop.child("Door", placed((-2.0, 2.06, FLOOR)))
    door.box((-0.06, 0, 0), (0.94, 0.04, 2.06), "frame", 0.004)
    door.box((0, -0.012, 0.01), (0.88, 0.03, 2.0), "door", 0.004)
    door.rod((0.80, -0.045, 1.02), 0.009, 0.11, "zinc", (1, 0, 0))


def add_shop(stage, palette):
    shop, rng = Prop(stage, palette, "/World/Shop"), np.random.default_rng(12)

    def prop(name, x, y, z=MAT_TOP, yaw=0.0, pitch=0.0):
        return shop.child(name, placed((x, y, z), yaw, pitch))

    bench = shop.child("Bench")
    bench.box((-0.10, -0.90, -0.040), (1.20, 0.90, 0.0), "oak_veneer_01", 0.0025, tile=0.9)
    for x in (-0.06, 1.12):
        for y in (-0.84, 0.80):
            bench.box((x, y, FLOOR), (x + 0.04, y + 0.04, -0.041), "charcoal", 0.002)
    add_mat(shop)
    # everything on the bench stands beyond the arms' reach
    solder_station(prop("Station", 0.90, 0.70, 0.0, -14))
    iron_stand(prop("IronStand", 0.865, 0.475, yaw=8), rng)
    reel(prop("SolderReel", 0.83, 0.335, yaw=40), 0.021, 0.046, 0.0005, "solder_wire", "black")
    for k, (color, x, y) in enumerate((("red", 0.985, 0.35), ("white", 0.995, 0.265), ("black", 0.91, 0.262))):
        reel(prop(f"WireReel_{color}", x, y, yaw=70 * k), 0.029, 0.040, 0.0008, color, "ivory")
    multimeter(prop("Multimeter", 1.085, 0.50, 0.0, -9, -6))
    bench_supply(prop("Supply", 0.965, -0.765, 0.0, 11))
    helping_hand(prop("HelpingHand", 0.905, 0.045, yaw=24))
    parts_tray(prop("Tray", 0.925, -0.175, yaw=-5), rng)
    flux_bottle(prop("Flux", 0.835, -0.535))
    mug(prop("Mug", 1.10, -0.50, 0.0, 160))
    screwdriver(prop("Driver", 0.80, -0.60, 0.0125, 20, 90))
    prop("Drawing", 0.80, -0.50, yaw=66).box((-0.1485, -0.105, 0.0), (0.1485, 0.105, 0.0003), "paper", 0.0001)
    prop("SocketStrip", 1.155, -0.18, 0.0, 3).box((0, 0, 0), (0.045, 0.36, 0.030), "white", 0.004)
    desk_lamp(shop.child("Lamp"))
    add_room(shop, rng)


def add_lights(stage, look, hdri):
    """Daylight through the window, the bench lamp, a ceiling panel and a faint workshop dome for reflections."""
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(float(look["dome_intensity"]))
    dome.CreateTextureFileAttr(Sdf.AssetPath(str(hdri)))
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    dome.AddRotateZOp().Set(float(look["dome_rotate_deg"]))
    bulb = LAMP_HEAD + 0.012 * unit(LAMP_AIM - LAMP_HEAD)
    for name, size, eye, target in (("window", (1.5, 1.15), (0.40, -2.16, 0.80), (0.40, 0.0, 0.10)),
                                    ("ceiling", (1.2, 0.6), (-0.15, -0.15, 1.95), (0.35, 0.0, 0.0)),
                                    ("lamp", 0.0575, bulb, LAMP_AIM)):
        area_light(stage, f"/World/Lights/{name}", size, eye, target, **look["lights"][name])
