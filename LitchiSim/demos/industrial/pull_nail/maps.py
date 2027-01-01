"""Procedural wood, forged steel and paint, written beside the stage that uses them."""

from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from demos.industrial.measure_board.scene import L, T, W
from litchisim.render.finish import normal_map, save_map

from .scene import CHEEK, NAIL, PRONG

GUTTER = 2.0
KNOT = 128.0
# Charts of the offcut and the hammer head: origin in the atlas and the two
# body axes that run along it. All lengths are in millimetres.
BOARD = SimpleNamespace(
    size=(L + 4, W + 3 * T + 12),
    scale=8192 / (L + 4),
    charts={
        (2, 1): (0, 0, 0, 1),
        (2, -1): (0, 0, 0, 1),
        (1, -1): (0, W + 3, 0, 2),
        (1, 1): (0, W + T + 6, 0, 2),
        (0, -1): (0, W + 2 * T + 9, 1, 2),
        (0, 1): (W + 8, W + 2 * T + 9, 1, 2),
    },
    low=(-L / 2 - GUTTER, -W / 2 - 1, -T / 2 - 1),
    span=(L + 4, W + 2, T + 2),
)
HEAD = SimpleNamespace(
    size=(170.0, 170.0),
    scale=4096 / 170.0,
    charts={
        (1, -1): (0, 0, 0, 2),
        (1, 1): (0, 46, 0, 2),
        (2, 1): (0, 92, 0, 1),
        (2, -1): (0, 123, 0, 1),
        (0, -1): (114, 0, 1, 2),
        (0, 1): (114, 46, 1, 2),
    },
    low=(-61.0, -15.0, -1.0),
    span=(112.0, 30.0, 45.0),
)


def ramp(a, b, x):
    s = np.clip((x - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


def mix(a, b, t):
    return np.asarray(a, "f") + (np.asarray(b, "f") - np.asarray(a, "f")) * t[..., None]


def cloud(shape, cells, rng, octaves=4):
    """Tileable noise with zero mean and unit deviation."""
    out = np.zeros(shape, "f")
    for k in range(octaves):
        n = [int(np.clip(round(c * 2**k), 1, s)) for c, s in zip(cells, shape, strict=True)]
        grid = np.pad(rng.standard_normal(n).astype("f"), 2, mode="wrap")
        box = (2, 2, n[1] + 2, n[0] + 2)
        out += 0.55**k * np.asarray(
            Image.fromarray(grid).resize(shape[::-1], Image.BICUBIC, box=box)
        )
    return (out - out.mean()) / out.std()


def scratches(shape, count, length, rng, *, angle=0.0, spread=np.pi, width=1):
    """Straight tool marks of random strength; ``length`` in pixels."""
    image = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(image)
    for x, y, a, h, v in zip(
        rng.uniform(0, shape[1], count),
        rng.uniform(0, shape[0], count),
        angle + rng.normal(0, spread, count),
        length * rng.lognormal(0, 0.6, count) / 2,
        rng.uniform(50, 255, count),
        strict=True,
    ):
        d = np.array([np.cos(a), np.sin(a)]) * h
        draw.line((x - d[0], y - d[1], x + d[0], y + d[1]), fill=int(v), width=width)
    return np.asarray(image, "f") / 255


def rings(x, y, z, *, pith=(14.0, -52.0), slope=0.020, spacing=2.3, knot=None, stray=0.0):
    """Latewood density of one solid trunk, so that growth rings meet at every edge."""
    dy = y - pith[0] - 0.02 * x - 5 * np.sin(x / 90 + 0.6)
    dz = z - pith[1] - slope * x - 1.7 * np.sin(x / 83)
    a = np.arctan2(dy, dz)
    r = np.hypot(dy, dz) + 0.9 * np.sin(3 * a + x / 60) + 0.4 * np.sin(x / 23 + 5 * a)
    d = np.full(np.broadcast_shapes(x.shape, y.shape, np.shape(z)), 1e3, "f")
    if knot is not None:
        d = np.hypot(x - knot, 1.15 * (dy + 0.05 * dz))
        d = d + 0.5 * np.sin(3 * np.arctan2(dy, x - knot))
        r = r + 6 * np.exp(-((d / 12) ** 2))
    # Good and poor years: neighbouring rings differ in width.
    s = r / spacing + 0.30 * np.sin(r / 8.3) + 0.22 * np.sin(r / 3.1 + 1) + stray
    s %= 1
    return ramp(0.30, 0.95, s) ** 2.6 * (1 - ramp(0.95, 1, s)), d


def write(folder, name, color=None, rough=None, height=None, pitch=1.0, **options):
    """Save the maps of one finish; the height field shares its units with ``pitch``."""
    out = {}
    if color is not None:
        out["color"] = save_map(folder / f"{name}_color.png", color)
    if rough is not None:
        out["rough"] = save_map(folder / f"{name}_rough.png", rough)
    if height is not None:
        out["normal"] = save_map(
            folder / f"{name}_normal.png", normal_map(height, pitch, **options)
        )
    return out


def paint(atlas, key, fill):
    """Pixel window of one chart and the body coordinates seen in it."""
    u, v, i, j = atlas.charts[key]
    s = atlas.scale
    rows = slice(round(v * s), round((v + atlas.span[j]) * s))
    cols = slice(round(u * s), round((u + atlas.span[i]) * s))
    p = [np.float32(fill)] * 3
    a = atlas.low[i] + (np.arange(cols.start, cols.stop) + 0.5) / s - u
    b = atlas.low[j] + (np.arange(rows.start, rows.stop) + 0.5) / s - v
    p[i], p[j] = np.meshgrid(a.astype("f"), b.astype("f"))
    return (rows, cols), p


def chart(atlas, key, points):
    """Texture coordinates of body-frame points on one chart."""
    u, v, i, j = atlas.charts[key]
    uv = np.c_[points[:, i] - atlas.low[i] + u, points[:, j] - atlas.low[j] + v]
    return np.c_[uv[:, 0] / atlas.size[0], 1 - uv[:, 1] / atlas.size[1]]


def offcut(folder):
    """Planed pine: cathedral grain on the face, matching rings on the edges and ends."""
    rng = np.random.default_rng(41)
    s = BOARD.scale
    shape = (round(BOARD.size[1] * s), 8192)
    color = np.zeros((*shape, 3), "f")
    rough, height = np.full(shape, 0.6, "f"), np.zeros(shape, "f")
    for key, fill in (
        ((2, 1), T / 2),
        ((1, -1), -W / 2),
        ((1, 1), W / 2),
        ((0, -1), -L / 2),
        ((0, 1), L / 2),
    ):
        window, (x, y, z) = paint(BOARD, key, fill)
        size = x.shape if key[0] else y.shape
        x, y, z = (np.broadcast_to(q, size) for q in (x, y, z))
        broad = cloud(size, (2, 3), rng)
        stray = 0.013 * cloud(size, (size[0] / 5, 34 if key[0] else 90), rng, 2)
        late, d = rings(x, y, z, knot=KNOT, stray=stray)
        late *= 0.86 + 0.14 * np.sin(np.hypot(y - 14, z + 52) / 5.1)
        if key[0]:
            fibre = cloud(size, (size[0] / 5, size[1] / 900), rng, 2)
            fibre = 0.6 * fibre + 0.6 * cloud(size, (size[0] / 14, 7), rng, 2)
            streak = cloud(size, (size[0] / 24, 5), rng, 2)
            late = np.clip(late * (1 + 0.20 * streak + 0.12 * fibre), 0, 1)
            pore = scratches(size, size[0] // 2, 2.6 * s, rng, spread=0.006, width=2)
            pore *= 0.6 + 0.6 * late
            relief = 0.004 * fibre + 0.010 * late - 0.012 * pore
        else:
            fibre = 0.6 * cloud(size, (size[0] / 4, size[1] / 4), rng, 1)
            pore = scratches(size, 260, 60 * s, rng, angle=1.1, spread=0.03, width=3)
            relief = 0.012 * fibre + 0.020 * pore
        tone = mix((0.730, 0.620, 0.475), (0.515, 0.360, 0.235), 0.90 * late)
        tone *= (1 + 0.050 * fibre + 0.026 * broad - 0.22 * pore)[..., None]
        if not key[0]:
            tone *= (0.80, 0.77, 0.74)
        core = 1 - ramp(6.2, 7.4, d)
        ring = 0.5 + 0.5 * np.sin(d * 5.2)
        tone = mix(tone, (0.300, 0.175, 0.100), core * (0.62 + 0.30 * ring))
        tone *= (1 - 0.42 * np.exp(-(((d - 7.1) / 0.6) ** 2)))[..., None]
        if key == (2, 1):
            # Pencil layout across the face, handling marks and dents of earlier work.
            line = np.exp(-(((x - NAIL - 0.004 * y) / 0.30) ** 2))
            # A crow's foot points at the line.
            tick = np.exp(-(((x - NAIL - 0.6 - abs(y + 31) * 0.8) / 0.26) ** 2))
            line += tick * (abs(y + 31) < 6.5)
            line *= 0.62 + 0.38 * ramp(-1.2, 0.6, fibre)
            tone = mix(tone, (0.25, 0.235, 0.225), 0.62 * np.clip(line, 0, 1))
            grime = ramp(0.7, 2.2, cloud(size, (3, 9), rng))
            tone *= (1 - 0.10 * grime)[..., None]
            for _ in range(16):
                px, py = rng.uniform(-170, 170), rng.uniform(-45, 45)
                if np.hypot(px - NAIL, py) < 22:
                    continue
                e = np.exp(-(((x - px) / rng.uniform(0.6, 2.2)) ** 2)
                           - ((y - py) / rng.uniform(0.5, 1.4)) ** 2)
                relief -= 0.16 * e
                tone *= (1 - 0.13 * e)[..., None]
            tone *= (1 - 0.10 * ramp(W / 2 - 1.8, W / 2, abs(y)))[..., None]
        color[window] = tone
        rough[window] = 0.56 - 0.10 * late + 0.02 * fibre + 0.03 * broad
        height[window] = relief
    return write(folder, "offcut", color, rough, height, 1 / s)


def bench(folder, size, planks):
    """Oiled hardwood planks with stains, cuts and old bench-dog holes."""
    rng = np.random.default_rng(73)
    s = 3.0
    shape = tuple(round(n * s) for n in size[::-1])
    x, y = np.meshgrid(
        (np.arange(shape[1], dtype="f") + 0.5) / s - size[0] / 2,
        size[1] / 2 - (np.arange(shape[0], dtype="f") + 0.5) / s,
    )
    width = size[1] / planks
    color = np.empty((*shape, 3), "f")
    height, grain = np.empty(shape, "f"), np.empty(shape, "f")
    edges = np.round(np.linspace(0, shape[0], planks + 1)).astype(int)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        part = np.s_[a:b]
        mid = y[part].mean()
        late, d = rings(
            x[part] + rng.uniform(-900, 900),
            y[part] - mid,
            np.float32(0),
            pith=(rng.uniform(-50, 50), -rng.uniform(35, 90)),
            slope=rng.uniform(0.018, 0.045) * rng.choice([-1, 1]),
            spacing=rng.uniform(2.6, 4.2),
        )
        fibre = cloud(late.shape, ((b - a) / 3, 22), rng, 2)
        tone = mix((0.445, 0.375, 0.290), (0.345, 0.275, 0.200), 0.62 * late)
        tone *= rng.uniform(0.86, 1.10) * (1 + rng.normal(0, 0.012, 3))
        color[part] = tone * (1 + 0.065 * fibre)[..., None]
        height[part] = 0.02 * fibre + 0.03 * late
        grain[part] = fibre
        edge = width / 2 - abs(y[part] - mid)
        color[part] *= (1 - 0.38 * np.exp(-edge / 2.4))[..., None]
    broad, spots = cloud(shape, (5, 7), rng), cloud(shape, (16, 21), rng, 5)
    worn = ramp(-0.6, 1.8, broad - 1.2 * (np.hypot(x / 620, y / 380) - 0.7))
    color = mix(color, color * 1.22 + 0.035, worn * 0.75)
    stain = ramp(1.5, 2.3, spots) * (0.6 + 0.4 * ramp(2.1, 1.6, spots))
    color *= (1 - 0.27 * stain)[..., None]
    cuts = scratches(shape, 520, 120 * s, rng, spread=0.24)
    cuts = np.maximum(cuts, scratches(shape, 340, 38 * s, rng))
    color = mix(color, color * 1.35 + 0.06, 0.42 * cuts)
    rough = 0.50 - 0.07 * worn + 0.045 * grain + 0.10 * stain + 0.12 * cuts
    height -= 0.07 * cuts
    # Rings left by finish tins, dried glue and flecks of old paint.
    for px, py, r in ((-250, 330, 41), (215, 268, 36), (242, 285, 36), (520, -360, 47)):
        d = np.hypot(x - px, y - py) - r
        ring = np.exp(-((d / 1.5) ** 2)) * ramp(-0.9, 0.6, spots + broad)
        color *= (1 - 0.38 * ring)[..., None]
    for _ in range(110):
        px, py = rng.uniform(-0.5, 0.5, 2) * size
        r = rng.lognormal(0.3, 0.55)
        i, j = round((size[1] / 2 - py) * s), round((px + size[0] / 2) * s)
        k = int(3 * r * s) + 2
        part = np.s_[max(i - k, 0) : i + k, max(j - k, 0) : j + k]
        d = np.hypot((x[part] - px) * rng.uniform(0.6, 1), y[part] - py)
        ink = rng.choice(3, p=[0.5, 0.35, 0.15])
        tint = ((0.72, 0.68, 0.58), (0.20, 0.14, 0.10), (0.33, 0.42, 0.43))[ink]
        dot = 1 - ramp(r * 0.75, r, d)
        color[part] = mix(color[part], tint, 0.7 * dot)
        height[part] += 0.10 * dot * (ink != 1)
    for py in (-234, 228):
        for px in np.arange(-480, 510, 156):
            d = np.hypot(x - px, y - py)
            hole = 1 - ramp(9.3, 9.9, d)
            color *= (1 - 0.95 * hole)[..., None]
            color *= (1 - 0.22 * np.exp(-(((d - 10.8) / 1.6) ** 2)))[..., None]
            rough = rough + (0.9 - rough) * hole
    return write(folder, "bench", color, rough, height, 1 / s)


def forging(shape, wear, rng, along, scale):
    """Black oxide that has worn through to steel, with drag marks along ``along``."""
    blotch = cloud(shape, (shape[0] / scale / 6, shape[1] / scale / 6), rng, 6)
    pits = cloud(shape, (shape[0] / scale * 1.6, shape[1] / scale * 1.6), rng, 3)
    drag = scratches(shape, 2600, 9 * scale, rng, angle=along, spread=0.10)
    stray = scratches(shape, 420, 6 * scale, rng)
    bare = ramp(0.28, 0.95, wear + 0.06 * blotch + 0.05 * pits + 0.24 * drag)
    color = mix((0.270, 0.264, 0.255), (0.720, 0.710, 0.692), bare)
    rust = ramp(1.2, 2.8, blotch + 0.35 * pits) * (1 - bare)
    color = mix(color, (0.255, 0.170, 0.110), 0.60 * rust)
    color *= (1 + 0.025 * blotch + 0.12 * stray * (1 - bare))[..., None]
    rough = 0.46 - 0.17 * bare + 0.035 * blotch + 0.09 * drag * bare + 0.15 * rust
    height = 0.011 * pits * (1 - 0.8 * bare) - 0.0035 * drag - 0.005 * stray
    return color, rough, height


def head(folder):
    """Wear where nails enter the V, along the rolling cheek and on exposed edges."""
    rng = np.random.default_rng(19)
    shape = (4096, 4096)
    wear = np.zeros(shape, "f")
    profile = np.vstack((PRONG[:, :3], CHEEK[1:, :3]))
    for key in HEAD.charts:
        window, (x, y, z) = paint(HEAD, key, 0)
        if key[0] == 0:
            wear[window] = 0.35
            continue
        tip = ramp(-18, -50, x)
        if key[0] == 1:
            low, top = (np.interp(x, profile[:, 0], profile[:, k]) for k in (1, 2))
            belly = np.exp(-(((x - 3) / 17) ** 2))
            wear[window] = (
                0.52 * tip
                + (0.45 + 0.55 * belly) * np.exp(-(((z - low) / 2.3) ** 2))
                + 0.42 * np.exp(-(((z - top) / 0.9) ** 2))
            )
        else:
            inner, outer = (np.interp(x, PRONG[:, 0], PRONG[:, k]) for k in (3, 4))
            fork = ramp(-15, -21, x)
            wear[window] = (
                0.30 + 0.45 * tip
                + 0.75 * fork * np.exp(-(((abs(y) - inner) / 2.4) ** 2))
                + 0.35 * fork * np.exp(-(((abs(y) - outer) / 0.9) ** 2))
            )
            if key[1] < 0:
                wear[window] += 0.95 * np.exp(-(((x - 3) / 19) ** 2))
    return write(
        folder, "head", *forging(shape, wear, rng, 0.0, HEAD.scale), 1 / HEAD.scale
    )


def shaft(folder):
    rng = np.random.default_rng(23)
    shape, scale = (2048, 1024), 2048 / 160
    v = np.linspace(1, 0, shape[0], dtype="f")[:, None]
    wear = 0.44 + 0.10 * np.sin(np.linspace(0, 8 * np.pi, shape[1])) ** 2 - 0.12 * v
    wear = np.broadcast_to(wear, shape).astype("f")
    return write(folder, "shaft", *forging(shape, wear, rng, np.pi / 2, scale), 1 / scale)


def panel(folder, size):
    """Stamped maker's panel of the shaft: oxide in the hollow, bright worn border."""
    rng = np.random.default_rng(53)
    s = 24
    w, h = (round(n * s) for n in size)
    x, y = np.meshgrid((np.arange(w) + 0.5) / s, (np.arange(h) + 0.5) / s)
    edge = np.minimum(np.minimum(x, size[0] - x), np.minimum(y, size[1] - y))
    image = Image.new("L", (h, w))
    ImageDraw.Draw(image).text(
        (h / 2, w / 2), "DROP  FORGED", 255, ImageFont.load_default(4.4 * s), "mm",
        stroke_width=3, stroke_fill=255,
    )
    text = np.asarray(image.rotate(90, expand=True).filter(ImageFilter.GaussianBlur(2)), "f") / 255
    wear = 0.10 + 0.75 * np.exp(-((edge / 0.55) ** 2)) + 0.62 * text
    color, rough, height = forging((h, w), wear.astype("f"), rng, np.pi / 2, s)
    height += 0.16 * text - 0.22 * ramp(0.2, 1.1, edge)
    return write(folder, "panel", 0.82 * color, rough + 0.06, height, 1 / s)


def steel(folder):
    """Bright tool steel for the striking face, the nail and the bench square."""
    rng = np.random.default_rng(29)
    shape = (1024, 1024)
    blotch, fine = cloud(shape, (5, 5), rng, 5), cloud(shape, (150, 150), rng, 2)
    marks = scratches(shape, 900, 130, rng)
    color = np.full((*shape, 3), (0.725, 0.728, 0.735), "f")
    color *= (1 + 0.020 * blotch - 0.10 * marks)[..., None]
    rough = 0.29 + 0.018 * blotch + 0.02 * fine + 0.10 * marks
    return write(folder, "steel", color, rough, 0.3 * fine - 1.0 * marks, 9.0, wrap=True)


def housing(folder):
    """Fine moulding texture, wiped fingerprints and hairline scuffs on the robot shells."""
    rng = np.random.default_rng(31)
    shape = (2048, 2048)
    smear, peel = cloud(shape, (7, 9), rng, 5), cloud(shape, (420, 420), rng, 2)
    hair = scratches(shape, 420, 110, rng)
    dust = ramp(0.6, 2.4, cloud(shape, (4, 5), rng, 6))
    color = np.full((*shape, 3), (0.610, 0.610, 0.600), "f")
    color *= (1 - 0.07 * dust - 0.07 * hair)[..., None]
    rough = 0.33 + 0.055 * smear + 0.02 * peel + 0.14 * hair + 0.10 * dust
    return write(folder, "housing", color, rough, 0.4 * peel - 0.5 * hair, 9.0, wrap=True)


def painted(folder):
    """Old wall paint over boards, thin on the raised grain."""
    rng = np.random.default_rng(37)
    shape = (1024, 2048)
    grain = cloud(shape, (120, 5), rng, 3)
    chip = ramp(2.3, 2.6, cloud(shape, (22, 16), rng, 5) + 0.35 * grain)
    soot = cloud(shape, (3, 5), rng, 5)
    color = np.full((*shape, 3), (0.505, 0.535, 0.500), "f")
    color *= (1 + 0.035 * soot + 0.025 * grain)[..., None]
    color = mix(color, (0.40, 0.29, 0.20), chip)
    rough = 0.58 + 0.05 * soot + 0.12 * chip
    return write(folder, "painted", color, rough, 0.5 * grain - 1.5 * chip, 9.0, wrap=True)


def lumber(folder):
    """Rough-sawn softwood for studs, shelves and tool handles."""
    rng = np.random.default_rng(43)
    shape = (1024, 2048)
    x, y = np.meshgrid(np.linspace(0, 600, shape[1]), np.linspace(-75, 75, shape[0]))
    late, _ = rings(x, y, np.float32(0), pith=(6, -48), slope=0.02, spacing=3.4)
    fibre = cloud(shape, (180, 9), rng, 3)
    color = mix((0.560, 0.455, 0.325), (0.430, 0.320, 0.215), 0.7 * late)
    color *= (1 + 0.06 * fibre + 0.05 * cloud(shape, (3, 4), rng))[..., None]
    return write(folder, "lumber", color, 0.62 + 0.04 * fibre, 0.6 * fibre, 9.0)


def mat(folder, size):
    """Self-healing mat with printed 25 mm squares and knife marks."""
    rng = np.random.default_rng(47)
    s = 4.6
    shape = tuple(round(n * s) for n in size[::-1])
    x, y = np.meshgrid(np.arange(shape[1]) / s, np.arange(shape[0]) / s)
    line = np.zeros(shape, "f")
    for q, n in ((x, size[0]), (y, size[1])):
        inside = (q > 12) & (q < n - 12)
        near = abs((q - 14 + 12.5) % 25 - 12.5)
        line = np.maximum(line, inside * (1 - ramp(0.15, 0.40, near)))
    for q, n in ((x, size[0]), (y, size[1])):
        line *= (q > 13) & (q < n - 13)
    cuts = scratches(shape, 150, 330, rng, spread=0.5)
    cuts = np.maximum(cuts, scratches(shape, 90, 260, rng, angle=np.pi / 2, spread=0.2))
    dust = cloud(shape, (4, 5), rng, 5)
    color = mix((0.125, 0.245, 0.215), (0.50, 0.56, 0.42), 0.62 * line)
    color = mix(color, (0.30, 0.38, 0.33), 0.55 * cuts)
    color = mix(color, (0.42, 0.36, 0.28), 0.20 * ramp(0.2, 2.2, dust))
    return write(folder, "mat", color, 0.62 + 0.05 * dust, -0.10 * cuts, 1 / s)
