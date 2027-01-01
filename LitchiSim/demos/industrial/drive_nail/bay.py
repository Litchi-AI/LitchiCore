"""Static joinery bay around the bench. Nothing here enters the physical model.

Dimensions are metres in the world frame. The back wall and counter fill the
band the two cameras actually see, between the bench top and about z = 0.4.
"""

import numpy as np

from demos.household.bead_sweeping.tools import panels

WALL = (0.172, 0.215, 0.185)
GROOVE = (0.022, 0.027, 0.024)
PLY = (0.52, 0.36, 0.21)
PINE = (0.60, 0.41, 0.23)
CURL = (0.70, 0.49, 0.28)
HANDLE = (0.36, 0.17, 0.066)
BLADE = (0.47, 0.49, 0.505)
CAST = (0.052, 0.058, 0.063)
OXIDE = (0.29, 0.055, 0.032)
TIN = (0.44, 0.455, 0.46)
LABEL = (0.66, 0.60, 0.46)
AMBER = (0.55, 0.27, 0.045)
SAWPLATE = (0.49, 0.50, 0.51)
COUNTER = -0.022
FRONT = 1.10
# Loose curls, kept off the sight lines from the last three shots to the nail.
CURLS = (
    (-0.196, 0.352), (-0.214, 0.292), (-0.262, 0.236), (-0.236, 0.205), (-0.082, 0.300),
    (-0.292, -0.052), (-0.240, -0.118), (0.072, -0.120), (0.121, -0.146), (0.262, -0.088), (0.330, 0.098),
)


def finishes(maps):
    return {
        (WALL, "rubber"): (1.075, {"maps": maps["paint"]}),
        (PLY, "rubber"): (0.62, {"maps": maps["ply"]}),
        (PINE, "rubber"): (0.74, {"maps": maps["pine"]}),
        (CURL, "rubber"): (0.31, {"maps": maps["curl"]}),
        (HANDLE, ""): (0.24, {"maps": maps["walnut"], "coat": 0.3}),
        (BLADE, "metal"): (0.112, {"maps": maps["forged"], "metal": 0.9, "rough": 0.46}),
        (SAWPLATE, "metal"): (0.83, {"maps": maps["plate"], "metal": 0.9}),
        (CAST, "metal"): (0.112, {"maps": maps["forged"], "metal": 0.55, "rough": 0.5}),
        (TIN, "metal"): (0.061, {"maps": maps["zinc"], "metal": 0.9}),
    }


def lathe(sc, at, profile, colour, finish="", axis="z", n=32):
    """Turn (height, radius) rows; doubled rows keep every shoulder crisp."""
    a = np.arange(n) * 2 * np.pi / n
    rows = np.repeat(np.asarray(profile, float), 2, axis=0)
    v = np.vstack([np.c_[r * np.cos(a), r * np.sin(a), np.full(n, h)] for h, r in rows])
    order = {"x": [2, 0, 1], "y": [1, 2, 0], "z": [0, 1, 2]}[axis]
    f = panels(len(rows), n, caps=True)
    sc.mesh(v[:, order] + at, f, colour, finish, smooth=True)


def loft(sc, sections, colour, finish, at=(0, 0, 0), yaw=0.0, smooth=False):
    """Skin a stack of matching convex sections, turned about z and moved into place."""
    v = np.asarray(sections, float)
    c, s = np.cos(yaw), np.sin(yaw)
    turned = v.reshape(-1, 3) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + at
    sc.mesh(turned, panels(len(v), v.shape[1], caps=True), colour, finish, smooth=smooth)


def plate(sc, outline, y, depth, colour, finish):
    """Extrude a convex x-z outline along y."""
    p = np.asarray(outline, float)
    v = np.vstack([np.c_[p[:, 0], np.full(len(p), y + s), p[:, 1]] for s in (0, depth)])
    sc.mesh(v, panels(2, len(p), caps=True), colour, finish)


def wall(sc):
    sc.box([0.7, FRONT + 0.06, 0.4], [6.4, 0.02, 2.4], GROOVE, "rubber")
    width = 0.148
    for i, x in enumerate(np.arange(-2.4, 3.8, width)):
        lift = 0.0016 * ((7 * i) % 5 - 2)
        sc.box([x, FRONT + 0.035 + lift, 0.4], [width - 0.005, 0.03, 2.4], WALL, "rubber")
    # Counter along the wall, with a proud front edge and a shallow back rail.
    sc.box([0.7, 0.955, COUNTER - 0.016], [6.2, 0.33, 0.032], PLY, "rubber")
    sc.box([0.7, 0.785, COUNTER - 0.026], [6.2, 0.018, 0.056], PINE, "rubber")
    sc.box([0.7, 0.95, -0.44], [6.2, 0.26, 0.76], GROOVE, "rubber")
    for x in np.arange(-2.2, 3.7, 0.44):
        for z, h in ((-0.155, 0.17), (-0.375, 0.25), (-0.655, 0.29)):
            sc.box([x, 0.812, z], [0.428, 0.018, h], WALL, "rubber")
            lathe(sc, [x, 0.776, z + 0.02], [(0, 0.012), (0.012, 0.014), (0.028, 0.007)], HANDLE, axis="y")


def chisels(sc):
    """A slotted rail with five bevel-edge chisels, one slot left empty."""
    y = FRONT - 0.014
    sc.box([-0.22, y, 0.170], [0.62, 0.044, 0.026], PINE, "rubber")
    for x, w in ((-0.47, 0.032), (-0.38, 0.025), (-0.29, 0.019), (-0.11, 0.013), (-0.02, 0.025)):
        plate(
            sc,
            [[x - w / 2, 0.050], [x + w / 2, 0.038], [x + w / 2, 0.160], [x - w / 2, 0.160]],
            y - 0.004,
            0.005,
            BLADE,
            "metal",
        )
        rows = [(0.183, 0.008), (0.191, 0.0105), (0.203, 0.0135), (0.240, 0.0155), (0.277, 0.014)]
        lathe(sc, [x, y, 0], [*rows, (0.287, 0.0115), (0.291, 0.006)], HANDLE)
        lathe(sc, [x, y, 0], [(0.181, 0.0095), (0.191, 0.0108)], AMBER, "metal")


def saw(sc):
    """Panel saw on two pegs above the counter."""
    y = FRONT + 0.005
    toe, heel = np.array([0.90, 0.135]), np.array([1.37, 0.150])
    plate(sc, [toe, toe + [0.004, 0.058], heel + [0, 0.078], heel - [0, 0.058]], y, 0.002, SAWPLATE, "metal")
    # Five millimetre rip teeth along the lower edge, raked toward the toe.
    low, high = toe + [0.004, 0], heel - [0, 0.058]
    count = int(np.linalg.norm(high - low) / 0.005)
    root = low + (high - low) * np.linspace(0, 1, count + 1)[:, None]
    tip = root[:-1] + [0.0008, -0.0038]
    corners = np.stack((root[:-1], tip, root[1:]), axis=1).reshape(-1, 2)
    v = np.vstack([np.c_[corners[:, 0], np.full(len(corners), y + d), corners[:, 1]] for d in (0, 0.002)])
    a = np.arange(0, 3 * count, 3)
    n = 3 * count
    f = [np.c_[a, a + 1, a + 2], np.c_[a + n, a + n + 2, a + n + 1]]
    f += [np.c_[a + i, a + n + i, a + i + 1] for i in (0, 1)] + [np.c_[a + n + i, a + n + i + 1, a + i + 1] for i in (0, 1)]
    sc.mesh(v, np.vstack(f), SAWPLATE, "metal")
    grip = heel + [0.052, 0.012]
    a = np.arange(28) * 2 * np.pi / 28
    c, s = np.cos(a), np.sin(a)
    ring = np.sign(c) * abs(c) ** 0.72, np.sign(s) * abs(s) ** 0.72
    inner = grip + np.c_[ring[0] * 0.021, ring[1] * 0.036] + [0.008, 0]
    outer = grip + np.c_[ring[0] * 0.062, ring[1] * 0.074]
    v = np.vstack([np.c_[p[:, 0], np.full(28, y + d), p[:, 1]] for p, d in (
        (outer, -0.012), (outer, 0.012), (inner, 0.012), (inner, -0.012), (outer, -0.012))])
    sc.mesh(v, panels(5, 28), HANDLE, "")
    for d in ([-0.046, 0.03], [-0.046, -0.028]):
        lathe(sc, [grip[0] + d[0], y - 0.013, grip[1] + d[1]], [(0, 0.006), (0.003, 0.006)], AMBER, "metal", "y")


def clamps(sc):
    for x, top in ((0.53, 0.66), (0.64, 0.62), (0.75, 0.68)):
        y = FRONT - 0.03
        sc.box([x, y, top - 0.30], [0.022, 0.007, 0.66], BLADE, "metal")
        for z in (top - 0.54, top - 0.29):
            sc.box([x - 0.034, y, z], [0.088, 0.024, 0.030], OXIDE, "")
            sc.box([x - 0.066, y, z + 0.018], [0.026, 0.024, 0.030], OXIDE, "")
        lathe(sc, [x - 0.066, y, top - 0.42], [(0, 0.0135), (0.085, 0.0155), (0.093, 0.010)], HANDLE)


def counter(sc):
    z = COUNTER
    # Joiner's mallet lying on its side, glue, finish, a jar of pencils and offcuts.
    sc.box([0.62, 0.93, z + 0.046], [0.135, 0.075, 0.090], PLY, "rubber")
    lathe(sc, [0.68, 0.93, z + 0.046], [(0, 0.012), (0.16, 0.0135), (0.21, 0.015), (0.218, 0.010)], PINE, "rubber", "x")
    lathe(sc, [-0.44, 0.94, z], [(0, 0.034), (0.118, 0.034), (0.145, 0.013), (0.160, 0.013)], LABEL)
    lathe(sc, [-0.44, 0.94, z], [(0.160, 0.0145), (0.176, 0.0125), (0.198, 0.004)], OXIDE)
    lathe(sc, [-0.44, 0.94, z], [(0.028, 0.0345), (0.092, 0.0345)], AMBER)
    lathe(sc, [-0.335, 0.97, z], [(0, 0.050), (0.108, 0.050), (0.108, 0.053), (0.114, 0.053)], TIN, "metal")
    lathe(sc, [-0.335, 0.97, z], [(0.022, 0.0505), (0.086, 0.0505)], OXIDE)
    lathe(sc, [-0.10, 0.95, z], [(0, 0.036), (0.088, 0.036), (0.088, 0.033), (0.02, 0.033)], TIN, "metal")
    for i, (dx, dy) in enumerate(((-0.014, 0.0), (0.006, 0.012), (0.016, -0.008), (-0.002, -0.016))):
        colour = (AMBER, OXIDE, HANDLE, AMBER)[i]
        base = np.array([-0.10 + dx, 0.95 + dy, z + 0.02])
        lean = np.array([dx, dy, 0]) * 1.3
        a = np.arange(6) * np.pi / 3
        ring = np.c_[0.0042 * np.cos(a), 0.0042 * np.sin(a), 0 * a]
        tall = 0.128 + 0.013 * i
        sc.mesh(np.vstack((base + ring, base + ring + lean + [0, 0, tall])), panels(2, 6, caps=True), colour, "")
    rng = np.random.default_rng(17)
    # Sorted offcuts: each pile keeps one width, with uneven ends and thickness.
    x = 0.94
    for w, count in ((0.145, 2), (0.095, 3), (0.12, 2), (0.145, 4), (0.095, 5), (0.145, 6), (0.12, 5)):
        base = z
        for _ in range(count):
            h, depth = rng.uniform(0.018, 0.034), rng.uniform(0.16, 0.26)
            slip = rng.normal(0, 0.0035)
            sc.box([x + w / 2 + slip, 1.09 - depth / 2, base + h / 2], [w, depth, h], (PINE, PLY)[int(rng.random() < 0.3)], "rubber")
            base += h + 0.0006
        x += w + rng.uniform(0.012, 0.03)


def jack_plane(sc):
    """Iron smoothing plane parked behind the stock on the left."""
    place = {"at": (-0.350, 0.345, 0.0), "yaw": 0.16}

    def part(profile, half, colour, finish, y=0.0):
        """Convex (x, z) outline extruded to a half width about y."""
        p = np.asarray(profile, float)
        loft(sc, [np.c_[p[:, 0], np.full(len(p), y + s * half), p[:, 1]] for s in (-1, 1)], colour, finish, **place)

    # Ground sole with rounded toe and heel, japanned bed and two humped cheeks.
    u = np.linspace(-1, 1, 41)
    x, w = 0.124 * u, 0.031 * (1 - 0.62 * np.clip((abs(u) - 0.86) / 0.14, 0, 1) ** 2)

    def ring(x, y0, y1, z0, z1):
        return [[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]]

    loft(sc, [ring(a, -b, b, 0.0, 0.005) for a, b in zip(x, w, strict=True)], BLADE, "metal", **place)
    loft(sc, [ring(a, 0.0035 - b, b - 0.0035, 0.005, 0.0068) for a, b in zip(0.97 * x, w, strict=True)], CAST, "metal", **place)
    x = np.linspace(-0.106, 0.104, 49)
    up = np.clip((0.104 - x) / 0.078, 0, 1), np.clip((x + 0.106) / 0.066, 0, 1)
    top = 0.0085 + 0.034 * np.prod([t * t * (3 - 2 * t) for t in up], axis=0)
    for a, b in ((-0.031, -0.0278), (0.0278, 0.031)):
        loft(sc, [ring(q, a, b, 0.004, h) for q, h in zip(x, top, strict=True)], BLADE, "metal", **place)
    # Frog, iron and lever cap share one 45 degree bed.
    part([[-0.050, 0.006], [0.016, 0.006], [-0.034, 0.056], [-0.050, 0.046]], 0.021, CAST, "metal")
    part([[0.0215, 0.0045], [0.0235, 0.0065], [-0.0615, 0.0915], [-0.0635, 0.0895]], 0.0255, BLADE, "metal")
    part([[0.0215, 0.0105], [0.0225, 0.0150], [-0.0310, 0.0720], [-0.0380, 0.0680]], 0.0240, TIN, "metal")
    a = np.arange(28) * 2 * np.pi / 28
    wheel = [np.c_[np.full(28, x), 0.0125 * np.cos(a), 0.034 + 0.0125 * np.sin(a)] for x in (-0.066, -0.057)]
    loft(sc, wheel, AMBER, "metal", **place)
    # Turned front knob and a sawn tote with a swept horn.
    h = np.linspace(0, 1, 25)
    r = np.interp(h, [0, 0.10, 0.30, 0.48, 0.72, 0.90, 1.0], [0.0150, 0.0135, 0.0088, 0.0115, 0.0172, 0.0135, 0.0030])
    r[1:-1] = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4
    loft(sc, [np.c_[0.076 + q * np.cos(a), q * np.sin(a), np.full(28, 0.0068 + 0.050 * k)] for k, q in zip(h, r, strict=True)], HANDLE, "", smooth=True, **place)
    centre = np.interp(h, [0, 0.25, 0.55, 0.80, 1.0], [-0.090, -0.084, -0.080, -0.088, -0.104])
    deep = np.interp(h, [0, 0.15, 0.50, 0.80, 0.93, 1.0], [0.024, 0.0165, 0.0135, 0.0165, 0.0130, 0.0050])
    thick = 0.0112 * np.interp(h, [0, 0.9, 1.0], [1.0, 1.0, 0.55])
    for q in (centre, deep):
        q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
    body = zip(h, centre, deep, thick, strict=True)
    loft(sc, [np.c_[c + d * np.cos(a), t * np.sin(a), np.full(28, 0.0068 + 0.088 * k)] for k, c, d, t in body], HANDLE, "", smooth=True, **place)


def nail_tin(sc):
    x, y = -0.150, 0.310
    lathe(sc, [x, y, 0], [(0, 0.035), (0.001, 0.036), (0.030, 0.036), (0.030, 0.0348), (0.004, 0.0348)], TIN, "metal", n=48)
    lathe(sc, [x, y, 0], [(0.0016, 0.03625), (0.0235, 0.03625)], OXIDE, n=48)
    rng = np.random.default_rng(9)
    for _ in range(46):
        r, a = 0.026 * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
        tilt = np.array([rng.normal(0, 0.8), rng.normal(0, 0.8), rng.uniform(0.25, 1.0)])
        tilt /= np.linalg.norm(tilt)
        side = np.cross(tilt, [0.3, 0.9, 0.1])
        side /= np.linalg.norm(side)
        basis = np.vstack((side, np.cross(tilt, side), tilt))
        top = np.array([x + r * np.cos(a), y + r * np.sin(a), rng.uniform(0.022, 0.034)])
        b = np.arange(12) * np.pi / 6
        rows = [(-0.014, 0.0012), (-0.001, 0.0012), (-0.001, 0.0038), (0.0, 0.0038)]
        v = np.vstack([np.c_[q * np.cos(b), q * np.sin(b), np.full(12, h)] for h, q in rows])
        v = v @ basis + top
        sc.mesh(v, panels(4, 12, caps=True), TIN, "metal")


def shavings(sc):
    """Curled ribbons and flat chips left on the bench, clear of the stock."""
    rng = np.random.default_rng(23)
    for x, y in CURLS:
        n, r0 = 90, rng.uniform(0.0024, 0.0042)
        t = np.linspace(0, rng.uniform(1.4, 2.3) * 2 * np.pi, n)
        # A loose curl opens as it leaves the plane and its torn edges waver.
        r = r0 * np.exp(rng.uniform(0.10, 0.17) * t) * (1 + 0.05 * np.sin(2.3 * t + x * 90))
        w, drift = rng.uniform(0.006, 0.011), rng.choice((-1, 1)) * rng.uniform(0.0005, 0.0011)
        half = [w / 2 * (1 + 0.10 * np.sin(k * t + y * 70)) * np.minimum(1, (n - np.arange(n)) / 14) ** 0.5 for k in (1.7, 2.9)]
        edge = [np.c_[r * np.cos(t), s * h + drift * t, 0.86 * r * np.sin(t)] for s, h in zip((-1, 1), half, strict=True)]
        v = np.vstack(edge)
        # The lowest turn sags flat, so the ribbon rests on a patch and not on a line.
        v[:, 2] = np.maximum(v[:, 2] - v[:, 2].min() - 0.20 * r[-1], 0) + 0.0003
        yaw = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(yaw), np.sin(yaw)
        v = v @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, 0]
        i = np.arange(n - 1)
        f = np.vstack((np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]))
        sc.mesh(v, f, CURL, "rubber", smooth=True)
    for _ in range(150):
        x, y = rng.uniform(-0.36, 0.36), rng.normal(0, 0.16)
        if abs(y) < 0.074 and abs(x) < 0.21:
            continue
        a = np.sort(rng.uniform(0, 2 * np.pi, 5))
        size = rng.uniform(0.0008, 0.0034)
        v = np.c_[x + size * np.cos(a), y + 0.55 * size * np.sin(a), rng.uniform(0.0003, 0.0012, 5)]
        sc.mesh(v, np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]), CURL, "rubber")


def dress(sc, maps):
    sc.parent = "/World"
    sc.finishes.update(finishes(maps))
    for part in (wall, chisels, saw, clamps, counter, jack_plane, nail_tin, shavings):
        part(sc)
