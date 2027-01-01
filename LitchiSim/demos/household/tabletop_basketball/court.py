"""Moulded cabinet and printed maple half-court. All labels are physical markings."""

from functools import partial

import numpy as np
from scipy.ndimage import gaussian_filter

from litchisim.render.finish import normal_map
from litchisim.render.ovrtx.solids import (
    Part,
    creased,
    grid_faces,
    lathe,
    merge,
    rounded_box,
    tube,
)

from .finishes import baked, fractal, mix, oak, ramp, scratches
from .scene import BOARD, FRONT, HOOP, PIVOT, RIM, SLOPE, W, circle, deck

# Rotations that take a part's z axis to the named direction.
ALONG = {
    "x": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
    "y": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]),
    "-y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
    "z": np.eye(3),
}


def slab(centre, size, corner, bevel=0.0006, axis="z"):
    """A plate with rounded corners and rolled rims; its thickness runs along ``axis``."""
    w, h, t = size
    a = (np.arange(4)[:, None] * np.pi / 2 + np.linspace(0, np.pi / 2, 9)).ravel()
    out = np.c_[np.cos(a), np.sin(a), 0 * a]
    core = np.repeat([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]], 9, axis=0)
    core = core * [w / 2 - corner, h / 2 - corner, 0] + (corner - bevel) * out
    core, out = np.vstack([core, core[:1]]), np.vstack([out, out[:1]])
    roll = np.r_[np.linspace(-np.pi / 2, 0, 5), np.linspace(0, np.pi / 2, 5)]
    z = np.r_[np.full(5, bevel - t / 2), np.full(5, t / 2 - bevel)]
    up = np.array([0, 0, 1])
    n = np.cos(roll)[:, None, None] * out + np.sin(roll)[:, None, None] * up
    v = core + bevel * n + z[:, None, None] * up
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(core, axis=0), axis=1))]
    uv = np.dstack(np.broadcast_arrays(along, v[:, :1, 2]))
    k = len(core)
    parts = [
        Part(v.reshape(-1, 3), grid_faces(10, k), n.reshape(-1, 3), uv.reshape(-1, 2))
    ]
    fan = np.c_[np.zeros(k - 1, int), np.arange(1, k), np.arange(2, k + 1)]
    for ring, d in ((v[-1], up), (v[0], -up)):
        cap = np.vstack([ring.mean(0), ring])
        f = fan if d[2] > 0 else fan[:, ::-1]
        parts.append(Part(cap, f, np.tile(d, (k + 1, 1)), cap[:, :2]))
    return merge(parts).moved(centre, ALONG[axis])


def disk(centre, radius, height, axis="z", bevel=0.0003):
    b, h = min(bevel, 0.4 * height), height / 2
    s = np.linspace(0, np.pi / 2, 4)
    rim = np.c_[radius - b + b * np.sin(s), b - h - b * np.cos(s)]
    outline = np.vstack([[0, -h], rim, rim[::-1] * [1, -1], [0, h]])
    return lathe(outline, 72).moved(centre, ALONG[axis])


def screw(centre, radius, axis="z"):
    """A button head with a hexagon socket. ``centre`` lies on its seat."""
    a = np.linspace(0, 2 * np.pi, 49)
    key = 0.42 * radius / np.cos(a % (np.pi / 3) - np.pi / 6)
    dome = [(1, 0), (1, 0.18), (0.93, 0.36), (0.79, 0.49), (0.6, 0.55)]
    rows = [(radius * r, radius * h) for r, h in dome]
    rows += [(key, 0.55 * radius), (key, 0.12 * radius), (0 * a, 0.12 * radius)]
    v = np.array([np.c_[r * np.cos(a), r * np.sin(a), 0 * a + h] for r, h in rows])
    f = grid_faces(len(rows), len(a))
    return creased(v.reshape(-1, 3), f, 30).moved(centre, ALONG[axis])


def rib(a, b, radius):
    """A raised bar with round ends."""
    s = np.sin(np.linspace(0, np.pi / 2, 6))
    along = np.r_[1 - np.cos(np.arcsin(s)), 0 * s] * radius
    length = np.linalg.norm(np.subtract(b, a))
    t = np.r_[along[:6], length - along[5::-1]] / length
    path = np.asarray(a) + t[:, None] * np.subtract(b, a)
    return tube(path, radius * np.maximum(np.r_[s, s[::-1]], 0.02), 20)


def outline(corners, radius):
    """A closed polygon with rounded corners, as points in its plane."""
    before = corners - np.roll(corners, 1, axis=0)
    after = np.roll(corners, -1, axis=0) - corners
    t = np.linspace(0, 1, 9)[:, None]
    points = []
    for p, a, b in zip(corners, before, after):
        start, end = p - radius * a / np.linalg.norm(a), p + radius * b / np.linalg.norm(b)
        points.append((1 - t) ** 2 * start + 2 * t * (1 - t) * p + t**2 * end)
    return np.concatenate(points)


def artwork():
    """The printed half-court, drawn in millimetres on real grain and then played on."""
    rng = np.random.default_rng(573)
    long, wide = 1000 * (FRONT - BOARD - 0.006), 2000 * W
    cols, rows = 4096, round(4096 * wide / long)
    pixel = long / cols
    x = (np.arange(cols, dtype=np.float32) + 0.5) * pixel
    y = (0.5 * wide - (np.arange(rows, dtype=np.float32) + 0.5) * pixel)[:, None]

    def cover(distance):
        """Coverage of the ink inside a signed distance in millimetres."""
        return np.clip(0.5 - distance / pixel, 0, 1)

    def box(cx, cy, w, h):
        return np.maximum(abs(x - cx) - w / 2, abs(y - cy) - h / 2)

    def ring(cx, r):
        return np.hypot(x - cx, y) - r

    # Eighteen strips, each cut from another part of the board.
    scan = oak()
    grain = scan.mean(2)
    grain = (grain - gaussian_filter(grain, 60)) / grain.std()
    strip = np.empty((rows, cols), np.float32)
    seam = np.zeros((rows, cols), np.float32)
    edges = np.linspace(0, rows, 19).round().astype(int)
    column = np.arange(cols) * 0.33
    for a, b in zip(edges[:-1], edges[1:]):
        oy, ox = rng.integers(0, 960 - 80), rng.integers(0, 2048 - 1400)
        r = oy + np.arange(b - a) * 0.33
        tone = grain[np.ix_(r.astype(int), (ox + column).astype(int))]
        strip[a:b] = 1 + 0.10 * tone + rng.uniform(-0.11, 0.08)
        joint = int(rng.integers(300, cols - 300))
        strip[a:b, joint:] += rng.uniform(-0.09, 0.09)
        seam[a : a + 3] = 1
        seam[a:b, joint : joint + 3] = 1
    strip = gaussian_filter(strip, 0.8)
    seam = gaussian_filter(seam, 0.8)
    color = np.array([0.62, 0.36, 0.145]) * strip[..., None] * (1 - 0.6 * seam)[..., None]

    white, ink = np.array([0.80, 0.74, 0.58]), np.array([0.012, 0.075, 0.080])
    orange = np.array([0.66, 0.075, 0.018])
    lines = gaussian_filter(scratches((rows, cols), 260, 260, rng, 0.0, 0.5), 0.9) * 1.5
    paint = np.zeros((rows, cols), np.float32)

    def lay(color, tint, mask):
        nonlocal paint
        mask = mask * (1 - 0.30 * lines.clip(0, 1))
        paint = np.maximum(paint, mask)
        return mix(color, tint, mask[..., None])

    outer = box(long / 2, 0, long - 17, wide - 17)
    key = box(69.6, 0, 122, 103)
    circle_mask = ring(130.7, 48)
    three = np.where(x > 92, ring(80, 114), np.inf)
    color = lay(color, ink, cover(-box(long / 2, 0, long - 9, wide - 9)))
    color = lay(color, ink, cover(key))
    for d in (outer, key, circle_mask, three, ring(long - 2, 32)):
        color = lay(color, white, cover(abs(d) - 1) * cover(outer - 1))
    color = lay(color, white, cover(np.where(x > 66, abs(ring(66, 34)) - 1, np.inf)))
    for px in (35, 57, 79, 101):
        for s in (-1, 1):
            color = lay(color, white, cover(box(px, s * 55.5, 2.2, 7.5)))
    for s in (-1, 1):
        for i in range(3):
            lean = abs(x - (207 + 11.4 * i) + 0.25 * s * (y - s * 89)) - 3.4
            color = lay(color, orange, cover(np.maximum(lean, abs(y - s * 89) - 6)))

    # The ball rolls down to the front stop and leaves its scuffs along the way.
    haze = fractal((rows, cols), (6, 6), rng, 0.8)
    travel = ramp(0.35, 1, haze) * (0.4 + 0.6 * x / long)
    color *= (1 - 0.14 * travel - 0.12 * lines)[..., None]
    rough = 0.24 + 0.16 * travel + 0.16 * lines + 0.10 * paint + 0.2 * seam
    height = -0.10 * seam - 0.004 * lines + 0.006 * paint
    return dict(color=color, rough=rough, normal=normal_map(height, pixel))


def court(sc):
    add = partial(sc.add, parent=sc.body("court"))
    maps = baked("court")(artwork)(sc.maps)
    sc.look("maple", **maps, specular=0.55, coat_weight=0.35, coat_roughness=0.12)
    feet = [[x, y, 0.002] for x in (-0.223, 0.134) for y in (-0.101, 0.101)]
    add("rubber", *(disk(p, 0.012, 0.004) for p in feet))
    add("navy", slab([-0.051, 0, 0.012], [0.420, 0.242, 0.016], 0.019, 0.003),
        slab([0.187, 0, 0.012], [0.134, 0.120, 0.016], 0.019, 0.003))
    add("teal", slab([-0.051, 0, 0.018], [0.418, 0.240, 0.005], 0.018, 0.002),
        slab([0.187, 0, 0.01775], [0.132, 0.118, 0.005], 0.018, 0.002))
    x0, x1 = BOARD + 0.006, FRONT
    n = np.array([SLOPE, 0, 1]) / np.hypot(1, SLOPE)
    corners = [[x0, -W, deck(x0)], [x1, -W, deck(x1)], [x1, W, deck(x1)], [x0, W, deck(x0)]]
    add("maple", Part(np.array(corners), np.array([[0, 1, 2], [2, 3, 0]]), np.tile(n, (4, 1)),
                      np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)))
    for s in (-1, 1):
        y = s * (W + 0.004)
        side = "y" if s > 0 else "-y"
        # Short return walls and the milk rub rail.
        add("teal", rounded_box([0.288, 0.008, 0.103], [-0.110, y, 0.068], 0.0015))
        add("milk", rounded_box([0.288, 0.009, 0.0042], [-0.110, y, 0.119], 0.0016))
        yy = y + s * 0.0041
        add("milk", rounded_box([0.265, 0.0006, 0.005], [-0.111, yy, 0.031], 0.0002))
        add("tangerine", rounded_box([0.265, 0.0006, 0.006], [-0.111, yy, 0.040], 0.0002))
        # Raised diagonal ribs moulded into the side panels.
        for a in range(5):
            x = -0.21 + 0.017 * a
            add("teal", rib([x, yy, 0.058], [x + 0.019, yy, 0.1], 0.0024))
        add("brass", *(screw([x, y + s * 0.004, 0.099], 0.0046, side) for x in (-0.23, 0.014)))
        # A moulded frame and a raised ball emblem.
        frame = np.array([[-0.244, 0.053], [0.028, 0.053], [0.028, 0.110], [-0.244, 0.110]])
        add("teal", tube(np.insert(outline(frame, 0.012), 1, yy - s * 0.0004, axis=1), 0.0011, 14, closed=True))
        t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        ball = [np.c_[np.cos(t), np.sin(t)], np.c_[np.linspace(-1, 1, 24), np.linspace(0.25, -0.25, 24)],
                np.c_[np.linspace(0.25, -0.25, 24) * -1, np.linspace(-1, 1, 24)]]
        for k in (-1, 1):
            u = np.linspace(-1, 1, 32)
            bend = np.c_[k * (0.30 + 0.42 * u**2), 0.93 * u]
            ball.append(bend @ np.array([[0.97, -0.24], [0.24, 0.97]]))
        for k, line in enumerate(ball):
            line = np.clip(line, -1, 1) * 0.0195 + [-0.040, 0.0815]
            add("teal", tube(np.insert(line, 1, yy - s * 0.0003, axis=1), 0.0010, 12, closed=not k))
    add("navy", rounded_box([0.006, 0.222, 0.044], [0.031, 0, 0.043], 0.0012))
    add("milk", rounded_box([0.007, 0.222, 0.0036], [0.031, 0, 0.064], 0.0014))
    backboard(sc)
    for s in (-1, 1):
        y = 0.021 * s
        side = "y" if s > 0 else "-y"
        add("navy", slab([0.042, y, 0.042], [0.018, 0.008, 0.050], 0.003, 0.0008),
            disk([PIVOT[0], y, PIVOT[2]], 0.009, 0.0084, "y"))
        add("brass", screw([PIVOT[0], y + 0.0042 * s, PIVOT[2]], 0.0055, side))
    add("steel", disk(PIVOT, 0.005, 0.044, "y"))
    add("navy", rounded_box([0.014, 0.026, 0.044], [0.047, 0, 0.042], 0.0008))
    # Recessed trim in the return housing.
    for i in (-1, 1):
        add("brass", rounded_box([0.154, 0.003, 0.00085], [0.16, 0.05 * i, 0.02065], 0.0003))
        for j, finish in enumerate(("tangerine", "milk", "navy")):
            y = i * (0.076 + j * 0.012)
            add(finish, rounded_box([0.104, 0.0041, 0.0006], [0.091, y, 0.02064], 0.0002))
        add("brass", *(screw([x, 0.106 * i, 0.0205], 0.0043) for x in (0.057, 0.138)))
    add("rubber", *(slab([x, 0, 0.02], [0.004, 0.054, 0.0024], 0.0016)
                    for x in (0.227, 0.235, 0.243)))


def backboard(sc):
    add = partial(sc.add, parent=sc.body("court"))
    x = BOARD + 0.006
    add("navy", rounded_box([0.012, 0.224, 0.251], [BOARD, 0, 0.191], 0.0016))
    for depth, thick, width, bottom, top, finish in [
        (0, 0.012, 0.225, 0.182, 0.349, "navy"),
        (0.0056, 0.002, 0.220, 0.186, 0.346, "milk"),
        (0.0061, 0.002, 0.210, 0.191, 0.341, "red"),
        (0.00655, 0.002, 0.201, 0.195, 0.337, "navy"),
    ]:
        size = width, top - bottom, thick
        add(finish, slab([BOARD + depth, 0, (top + bottom) / 2], size, 0.013, 0.00065, "x"))
    face = x + 0.0018
    add("milk", *(rounded_box([0.001, 0.114, 0.005], [face, 0, z], 0.0004) for z in (0.227, 0.293)),
        *(rounded_box([0.001, 0.005, 0.0612], [face, y, 0.26], 0.0002) for y in (-0.0545, 0.0545)))
    for s in (-1, 1):
        add("brass", *(screw([x + 0.0015, 0.086 * s, z], 0.0034, "x") for z in (0.208, 0.324)))
        for j, finish in enumerate(("yellow", "tangerine", "red")):
            y = (0.029 + j * 0.018) * s
            add(finish, rounded_box([0.001, 0.015, 0.0038], [face, y, 0.315], 0.0004))
    a = np.arange(11) * np.pi / 5 + np.pi / 2
    r = np.r_[np.tile([0.013, 0.0058], 5), 0.013]
    rows = [np.c_[0 * a + d, k * r * np.cos(a), k * r * np.sin(a)]
            for k, d in ((1, 0), (1, 0.0011), (0, 0.0024))]
    star = creased(np.vstack(rows), grid_faces(3, 11), 10)
    add("yellow", star.moved([x + 0.0014, 0, 0.315]))
    add("red", rounded_box([0.008, 0.043, 0.023], [x + 0.006, 0, 0.222], 0.0014),
        rounded_box([0.022, 0.028, 0.0055], [x + 0.014, 0, 0.228], 0.0014))
    add("steel", *(screw([x + 0.0098, y, 0.219], 0.0026, "x") for y in (-0.016, 0.016)))
    add("enamel", tube(circle(HOOP, RIM, 160), 0.003, 28, closed=True))
