"""Deterministic procedural maps for the harness station. Every map is drawn here; there are no photo textures.

Colours are linear light. Each function writes PNG files into ``folder`` and returns their paths.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

from litchisim.render.finish import encoded, normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep

WORKTOP = 1.58, 1.08  # metres covered by the worktop map
LINER = 0.616, 0.456
BOARD = 1.10, 0.62
CARD = 0.090, 0.030
CARDS = 16
PRINT = 0.108  # one repeat of the insulation print


def save(folder, name, **maps):
    return {
        kind: save_map(
            folder / f"{name}_{kind}.png", encoded(x) if kind == "color" else x
        )
        for kind, x in maps.items()
    }


def cloud(shape, cells, rng, octaves=4, gain=0.5):
    """Tileable noise with unit deviation; ``cells`` is the coarsest grid (rows, columns)."""
    total = np.zeros(shape, np.float32)
    for k in range(octaves):
        rows, cols = (min(c * 2**k, n) for c, n in zip(cells, shape))
        grid = np.pad(rng.standard_normal((rows, cols)).astype(np.float32), 4, mode="wrap")
        box = (4, 4, 4 + cols, 4 + rows)
        layer = Image.fromarray(grid).resize(shape[::-1], Image.Resampling.BICUBIC, box=box)
        total += gain**k * np.asarray(layer)
    return (total - total.mean()) / total.std()


def step(a, b, x):
    return smoothstep((np.asarray(x) - a) / (b - a))


def mix(a, b, weight):
    return a * (1 - weight) + b * weight


def tint(color, value):
    """A colour times a brightness map."""
    return np.asarray(color, np.float32) * value[..., None]


def scratches(shape, count, length, rng, *, angle=None, spread=0.0, width=1):
    """Tileable straight marks, 0..1, up to ``length`` pixels long."""
    h, w = shape
    image = Image.new("L", (w, h))
    pen = ImageDraw.Draw(image)
    turn = rng.uniform(0, np.pi, count) if angle is None else rng.normal(angle, spread, count)
    size = length * rng.beta(1.2, 3.0, count)
    for x, y, a, s, v in zip(
        rng.uniform(0, w, count), rng.uniform(0, h, count), turn, size, rng.integers(60, 256, count)
    ):
        dx, dy = s * np.cos(a), s * np.sin(a)
        for ox in (-w, 0, w):
            for oy in (-h, 0, h):
                ends = x + ox, y + oy, x + ox + dx, y + oy + dy
                if max(ends[0], ends[2]) > 0 and max(ends[1], ends[3]) > 0:
                    if min(ends[0], ends[2]) < w and min(ends[1], ends[3]) < h:
                        pen.line(ends, fill=int(v), width=width)
    return np.asarray(image, np.float32) / 255


def fingerprints(shape, pitch, count, rng):
    """Skin grease: oval prints with ridges 0.45 mm apart, ``pitch`` metres per pixel."""
    h, w = shape
    out = np.zeros(shape, np.float32)
    r = int(0.011 / pitch)
    y, x = np.mgrid[-r:r, -r:r].astype(np.float32) * pitch
    for _ in range(count):
        a = rng.uniform(0, np.pi)
        u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
        bend = np.hypot(u - rng.uniform(-0.002, 0.002), 1.5 * (v + 0.004))
        ridge = 0.5 + 0.5 * np.sin(2 * np.pi * bend / 0.00045)
        oval = 1 - step(0.6, 1.0, np.hypot(u / 0.0075, v / 0.010))
        patch = oval * (0.45 + 0.55 * ridge) * rng.uniform(0.3, 1.0)
        i, j = rng.integers(h), rng.integers(w)
        rows, cols = (np.arange(-r, r) + i) % h, (np.arange(-r, r) + j) % w
        out[np.ix_(rows, cols)] = np.maximum(out[np.ix_(rows, cols)], patch)
    return out


def write(pen, at, text, size, fill, anchor="lm"):
    pen.text(at, text, font=ImageFont.load_default(size=size), fill=fill, anchor=anchor)


def insulation(folder, name, color, text, ink, seed, shape=(1024, 4096)):
    """Extruded jacket: one print repeat along the columns, one turn along the rows."""
    rng = np.random.default_rng(seed)
    h, w = shape
    plate = Image.new("L", (w, h))
    write(ImageDraw.Draw(plate), (w * 0.05, h * 0.5), text, h * 0.130, 255)
    plate = plate.filter(ImageFilter.MaxFilter(5))
    # Ink sits on the high spots of the jacket, so the print is slightly broken.
    grain = cloud(shape, (h // 16, w // 16), rng, 3)
    print_ = np.asarray(plate, np.float32) / 255 * step(-3.4, -1.6, grain)
    die_lines = cloud((h, 8), (h // 6, 1), rng, 2).mean(1, keepdims=True)
    haze = cloud(shape, (5, 6), rng, 5)
    rub = scratches(shape, 420, w * 0.09, rng, angle=0, spread=0.12, width=2)
    rub = gaussian_filter(rub, 0.8) * step(-0.4, 1.4, cloud(shape, (2, 7), rng, 3))
    dirt = step(0.2, 2.6, 0.5 * haze + 0.9 * cloud(shape, (40, 5), rng, 4))
    value = 1 + 0.035 * haze + 0.02 * grain
    base = mix(tint(color, value), np.asarray(color) * 0.45 + 0.012, 0.35 * dirt[..., None])
    base = mix(base, np.asarray(color) * 0.75 + 0.05, 0.35 * rub[..., None])
    rough = 0.40 + 0.03 * haze + 0.12 * dirt + 0.10 * rub + 0.10 * print_ + 0.02 * grain
    height = 2.2e-6 * grain + 1.6e-6 * die_lines - 3e-6 * rub + 2.5e-6 * print_
    return save(
        folder,
        name,
        color=mix(base, np.asarray(ink), 0.92 * print_[..., None]),
        rough=rough,
        normal=normal_map(height, PRINT / w, wrap=True),
    )


def nylon(folder, tile, seed=11, n=2048):
    """Black glass-filled nylon from a spark-eroded mould."""
    rng = np.random.default_rng(seed)
    pitch = tile / n
    pits = cloud((n, n), (int(tile / 0.00022),) * 2, rng, 2)
    haze = cloud((n, n), (5, 5), rng, 5)
    fibre = gaussian_filter(scratches((n, n), 5200, 0.0009 / pitch, rng), 0.7)
    rub = scratches((n, n), 160, 0.010 / pitch, rng, width=2)
    prints = fingerprints((n, n), pitch, 5, rng)
    color = tint((0.0165, 0.0172, 0.0185), 1 + 0.04 * haze) + 0.020 * fibre[..., None]
    return save(
        folder,
        "nylon",
        color=color + 0.030 * rub[..., None],
        rough=0.46 + 0.01 * haze - 0.05 * fibre - 0.10 * prints + 0.05 * rub,
        normal=normal_map(5.5e-6 * pits - 5e-6 * rub, pitch, wrap=True),
    )


def rubber(folder, tile, seed=12, n=1024):
    """Slate silicone jaw pad with a moulded pyramid grip, 1.6 mm pitch."""
    rng = np.random.default_rng(seed)
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n * round(tile / 0.0016)
    a, b = abs((x + y) % 1 - 0.5) * 2, abs((x - y) % 1 - 0.5) * 2
    groove = 1 - step(0.10, 0.34, np.minimum(a, b))
    dust = step(-0.3, 2.2, cloud((n, n), (6, 6), rng, 5))
    value = 1 - 0.45 * groove + 0.22 * dust * (1 - groove)
    fine = cloud((n, n), (180, 180), rng, 2)
    return save(
        folder,
        "rubber",
        color=tint((0.075, 0.090, 0.104), value),
        rough=0.62 + 0.10 * dust + 0.02 * fine,
        normal=normal_map(-1.3e-4 * groove + 3e-6 * fine, tile / n, wrap=True),
    )


def plating(folder, name, color, tile, seed, n=1024):
    """Bright plating with fine handling scratches and dull patches."""
    rng = np.random.default_rng(seed)
    haze = cloud((n, n), (5, 5), rng, 5)
    lines = scratches((n, n), 1500, n * 0.35, rng, angle=0, spread=0.10)
    lines += 0.6 * scratches((n, n), 260, n * 0.12, rng)
    dull = step(0.3, 2.0, haze)
    grain = cloud((n, n), (n // 4, n // 60), rng, 2)
    return save(
        folder,
        name,
        color=tint(color, 1 - 0.20 * dull + 0.03 * grain),
        rough=0.20 + 0.13 * dull + 0.09 * lines + 0.03 * grain,
        normal=normal_map(5e-7 * grain - 1.6e-6 * lines, tile / n, wrap=True),
    )


def shell(folder, tile, seed=14, n=4096):
    """Robot paint: slight orange peel, wiped haze, fingerprints and a few hairlines."""
    rng = np.random.default_rng(seed)
    pitch = tile / n
    peel = cloud((n, n), (int(tile / 0.0016),) * 2, rng, 2)
    haze = cloud((n, n), (4, 4), rng, 6)
    wipe = cloud((n, n), (90, 5), rng, 2)
    prints = fingerprints((n, n), pitch, 26, rng)
    hair = scratches((n, n), 70, 0.05 / pitch, rng)
    value = 1 - 0.035 * step(0.2, 2.2, haze) - 0.10 * hair
    return save(
        folder,
        "shell",
        color=tint((0.38, 0.38, 0.37), value),
        rough=0.27 + 0.030 * haze + 0.018 * wipe + 0.16 * prints + 0.12 * hair,
        normal=normal_map(7e-6 * peel - 1.5e-6 * hair, pitch, wrap=True),
    )


def machined(folder, tile, seed=15, n=2048):
    """Clear-anodised aluminium with fine cutter lines and handling marks."""
    rng = np.random.default_rng(seed)
    lines = cloud((n, n), (n // 6, 3), rng, 2)
    marks = scratches((n, n), 90, n * 0.10, rng)
    return save(
        folder,
        "machined",
        color=tint((0.42, 0.43, 0.445), 1 + 0.012 * lines + 0.12 * marks),
        rough=0.40 + 0.010 * lines - 0.05 * marks,
        normal=normal_map(2e-7 * lines - 1.5e-6 * marks, tile / n, wrap=True),
    )


def milled(folder, tile, seed=30, n=2048):
    """Grey acetal block with the arcs of a face mill, rubbed by the leads."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    arcs = np.sin(2 * np.pi * (x + 0.12 * np.cos(2 * np.pi * y)) * round(tile / 0.0014))
    marks = scratches((n, n), 420, n * 0.12, rng, angle=0, spread=0.35, width=2)
    return save(
        folder,
        "milled",
        color=tint((0.088, 0.094, 0.098), 1 + 0.04 * arcs + 0.45 * marks),
        rough=0.38 + 0.04 * arcs + 0.10 * marks,
        normal=normal_map(6e-6 * arcs - 6e-6 * marks, tile / n, wrap=True),
    )


def powder(folder, name, color, tile, seed, wear=1.0, n=2048):
    """Powder-coated sheet metal: orange peel, scuffs, and patches rubbed through to a grey primer."""
    rng = np.random.default_rng(seed)
    pitch = tile / n
    peel = cloud((n, n), (int(tile / 0.0011),) * 2, rng, 2)
    haze = cloud((n, n), (4, 4), rng, 6)
    patch = 1.0 * cloud((n, n), (9, 9), rng, 3) + 0.9 * cloud((n, n), (60, 60), rng, 4, 0.7)
    chip = 0.8 * step(3.6 - 0.75 * wear, 4.3 - 0.75 * wear, patch)
    rub = gaussian_filter(scratches((n, n), int(260 * wear), 0.05 / pitch, rng, width=2), 0.7)
    base = tint(color, 1 + 0.05 * haze)
    base = mix(base, np.asarray(color) * 0.7 + 0.055, 0.45 * rub[..., None])
    return save(
        folder,
        name,
        color=mix(base, np.array([0.17, 0.18, 0.185]), chip[..., None]),
        rough=0.40 + 0.04 * haze + 0.12 * rub + 0.1 * chip,
        normal=normal_map(1e-5 * peel - 3e-5 * chip - 4e-6 * rub, pitch, wrap=True),
    )


def liner(folder, seed=17, shape=(3032, 4096)):
    """Conductive rubber mat of the lead tray: pebbled, dusty, scuffed by connectors and leads."""
    rng = np.random.default_rng(seed)
    pitch = LINER[0] / shape[1]
    pebble = cloud(shape, (int(LINER[1] / 0.0009), int(LINER[0] / 0.0009)), rng, 2)
    haze = cloud(shape, (3, 4), rng, 7, 0.62)
    y, x = np.mgrid[0 : shape[0] : 2, 0 : shape[1] : 2].astype(np.float32) * pitch
    arcs = np.zeros(x.shape, np.float32)
    for _ in range(26):  # leads dragged over the mat leave faint pale arcs
        cx, cy, r = rng.uniform(-0.1, 0.7), rng.uniform(-0.1, 0.6), rng.uniform(0.05, 0.3)
        a = np.arctan2(y - cy, x - cx)
        near = np.exp(-(((np.hypot(x - cx, y - cy) - r) / rng.uniform(0.0006, 0.002)) ** 2))
        arcs = np.maximum(arcs, near * step(0.2, 0.8, np.cos(a - rng.uniform(-3.1, 3.1))) * rng.uniform(0.3, 1))
    arcs = arcs.repeat(2, 0).repeat(2, 1) * step(-1.2, 0.8, pebble + 0.5 * haze)
    marks = scratches(shape, 520, 0.035 / pitch, rng, width=2) * step(-0.8, 0.6, pebble)
    dust = step(0.2, 2.6, haze + 0.35 * pebble)
    lint = scratches(shape, 260, 0.004 / pitch, rng, width=1)
    value = 1 + 0.10 * haze + 0.10 * pebble
    color = tint((0.050, 0.056, 0.060), value)
    color += np.array([0.075, 0.074, 0.070]) * (0.32 * dust + 0.42 * arcs + 0.5 * marks)[..., None]
    return save(
        folder,
        "liner",
        color=color + 0.16 * lint[..., None],
        rough=0.60 + 0.05 * haze + 0.10 * dust + 0.05 * arcs,
        normal=normal_map(2.2e-5 * pebble - 1.0e-5 * marks, pitch),
    )


def worktop(folder, seed=18, shape=(2800, 4096)):
    """Oiled beech staves along x, and the matching end grain for the short sides."""
    rng = np.random.default_rng(seed)
    pitch = WORKTOP[0] / shape[1]
    staves = 25
    row = np.arange(shape[0]) / shape[0] * staves
    index, across = row.astype(int), row % 1
    column = np.arange(shape[1]) * pitch
    color = np.empty((*shape, 3), np.float32)
    height = np.zeros(shape, np.float32)
    shade = np.empty(staves)
    grain = cloud((shape[0] * 2, shape[1]), (520, 9), rng, 3, 0.6)
    fleck = step(1.5, 2.6, cloud((shape[0] * 2, shape[1]), (1500, 210), rng, 2))
    for k in range(staves):
        rows = np.flatnonzero(index == k)
        cuts = np.cumsum(rng.uniform(0.28, 0.62, 8)) - rng.uniform(0, 0.4)
        piece = np.searchsorted(cuts, column)
        tone = rng.normal(0, 0.10, len(cuts) + 1)
        shift = rng.integers(0, shape[0], len(cuts) + 1)
        shade[k] = tone[-1]
        for j in np.unique(piece):
            cols = np.flatnonzero(piece == j)
            at = np.ix_(rows + shift[j], cols)
            g, f = grain[at], fleck[at]
            value = 1 + tone[j] + 0.085 * g - 0.20 * f
            warm = np.array([0.43, 0.285, 0.165]) * (1 + np.array([0.0, 0.25, 0.5]) * tone[j])
            color[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = value[..., None] * warm
            height[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = 6e-6 * g - 1.4e-5 * f
        joint = np.isin(np.arange(shape[1]), np.searchsorted(column, cuts))
        color[np.ix_(rows, np.flatnonzero(joint))] *= 0.55
    seam = np.exp(-((np.minimum(across, 1 - across) * WORKTOP[1] / staves / 0.0005) ** 2))
    color *= 1 - 0.45 * seam[:, None, None]
    height -= 5e-5 * seam[:, None]
    haze = cloud(shape, (4, 6), rng, 6, 0.6)
    grime = step(0.3, 2.4, haze)
    marks = scratches(shape, 900, 0.09 / pitch, rng)
    color *= (1 - 0.10 * grime - 0.20 * marks)[..., None]
    pen_layer = Image.new("L", shape[::-1])
    pen = ImageDraw.Draw(pen_layer)
    for x, y, r in ((0.98, 0.12, 0.038), (1.33, 0.86, 0.036), (0.30, 0.16, 0.041)):  # mug rings
        box = [(x - r) / pitch, (y - r) / pitch, (x + r) / pitch, (y + r) / pitch]
        pen.arc(box, 20, 330, fill=120, width=6)
    ring = gaussian_filter(np.asarray(pen_layer, np.float32) / 255, 1.6)
    color *= (1 - 0.8 * ring * step(-1, 1, haze))[..., None]
    end = np.empty((1024, 1024, 3), np.float32)  # one stave per 1/8 of the tile
    yy, xx = np.mgrid[0:1024, 0:1024] / 1024.0
    for k in range(8):
        cx, cy = rng.uniform(-0.2, 0.3), rng.uniform(-0.9, 1.9)
        x = xx % 0.125
        rings = np.sin(2 * np.pi * np.hypot(x - cx, yy - cy) / rng.uniform(0.018, 0.032))
        value = (0.60 + rng.normal(0, 0.05)) * (1 + 0.10 * rings)
        cols = slice(k * 128, k * 128 + 128)
        end[:, cols] = value[:, cols, None] * np.array([0.40, 0.255, 0.140])
        end[:, k * 128] *= 0.4
    pores = step(1.2, 2.2, cloud((1024, 1024), (330, 330), rng, 1))
    save(folder, "worktop_end", color=end * (1 - 0.35 * pores[..., None]))
    return save(
        folder,
        "worktop",
        color=color,
        rough=0.47 + 0.05 * haze * 0.5 + 0.10 * grime - 0.05 * marks + 0.12 * ring,
        normal=normal_map(height - 8e-6 * marks, pitch),
    )


def concrete(folder, tile, seed=19, n=2048):
    """Grey epoxy floor with trolley marks."""
    rng = np.random.default_rng(seed)
    haze = cloud((n, n), (5, 5), rng, 7, 0.65)
    marks = scratches((n, n), 160, n * 0.4, rng, width=3)
    return save(
        folder,
        "floor",
        color=tint((0.20, 0.205, 0.20), 1 + 0.10 * haze - 0.30 * marks),
        rough=0.34 + 0.05 * haze + 0.15 * marks,
        normal=normal_map(6e-5 * haze, tile / n, wrap=True),
    )


def plaster(folder, tile, seed=20, n=2048):
    """Rolled wall paint."""
    rng = np.random.default_rng(seed)
    nap = cloud((n, n), (int(tile / 0.005),) * 2, rng, 3)
    haze = cloud((n, n), (3, 3), rng, 6)
    return save(
        folder,
        "wall",
        color=tint((0.42, 0.435, 0.425), 1 + 0.035 * haze + 0.012 * nap),
        rough=0.62 + 0.03 * haze,
        normal=normal_map(4e-5 * nap, tile / n, wrap=True),
    )


def moulding(folder, tile, seed=21, n=2048):
    """Roughness and normals shared by every polypropylene bin; colours stay plain values."""
    rng = np.random.default_rng(seed)
    pitch = tile / n
    nap = cloud((n, n), (int(tile / 0.0009),) * 2, rng, 2)
    haze = cloud((n, n), (4, 4), rng, 6)
    rub = scratches((n, n), 420, 0.05 / pitch, rng, width=2)
    return save(
        folder,
        "moulding",
        rough=0.42 + 0.04 * haze + 0.16 * rub,
        normal=normal_map(7e-6 * nap - 1.2e-5 * rub, pitch, wrap=True),
    )


def carton(folder, tile, seed=22, n=2048):
    """Corrugated board: kraft fibres, flute lines showing through and scuffed high spots."""
    rng = np.random.default_rng(seed)
    y = np.mgrid[0:n, 0:n][0] / n
    flute = np.sin(2 * np.pi * y * round(tile / 0.007))
    fibre = cloud((n, n), (n // 6, n // 24), rng, 2)
    scuff = gaussian_filter(scratches((n, n), 160, n * 0.10, rng, width=3), 1.0) * step(-0.5, 0.8, flute)
    return save(
        folder,
        "carton",
        color=tint((0.33, 0.215, 0.118), 1 + 0.05 * fibre + 0.05 * flute + 0.22 * scuff),
        rough=0.78 + 0.02 * fibre,
        normal=normal_map(6e-5 * flute + 6e-6 * fibre, tile / n, wrap=True),
    )


STOCK = (
    ("RT-M6", "Ring terminal 10 mm2, tin"),
    ("FER-16", "Ferrule 16 mm2, red"),
    ("HSG-08", "Housing 8 way, black"),
    ("GRM-12", "Grommet 12 mm, EPDM"),
    ("CLP-09", "Edge clip, natural PA66"),
    ("SLV-10", "Heat-shrink 10 / 5 mm"),
    ("HSG-04", "Housing 4 way, grey"),
    ("RT-M8", "Ring terminal 16 mm2, tin"),
    ("SEA-05", "Wire seal, blue"),
    ("TIE-20", "Cable tie 200 mm, black"),
    ("PIN-28", "Contact 2.8 mm, gold"),
    ("HSG-12", "Housing 12 way, blue"),
    ("LCK-02", "Lock plate, orange"),
    ("GRM-20", "Grommet 20 mm, EPDM"),
    ("KIT-41", "Harness kit 41, lead A-D"),
    ("KIT-42", "Harness kit 42, lead A-C"),
)


def cards(folder, seed=23):
    """Bin cards stacked in one image, first card at the top."""
    rng = np.random.default_rng(seed)
    w, h = 1536, 512
    sheet = Image.new("L", (w, h * CARDS), 255)
    pen = ImageDraw.Draw(sheet)
    for k, (code, text) in enumerate(STOCK):
        y = k * h
        pen.rectangle((10, y + 10, w - 10, y + h - 10), outline=60, width=6)
        write(pen, (70, y + 150), code, 190, 15)
        write(pen, (74, y + 330), text, 82, 40)
        write(pen, (74, y + 438), f"BIN {k // 7 + 1}-{k % 7 + 1:02d}", 58, 90)
        x = 940
        while x < w - 90:
            bar = int(rng.integers(5, 17))
            pen.rectangle((x, y + 60, x + bar, y + 235), fill=20)
            x += bar + int(rng.integers(5, 17))
    paper = np.asarray(sheet, np.float32)[..., None] / 255
    tone = 1 + 0.03 * cloud(paper.shape[:2], (48, 4), rng, 4)
    return save(folder, "cards", color=0.025 + 0.68 * paper * tone[..., None] * np.array([1.0, 0.985, 0.93]))


def order(folder, seed=31, shape=(2100, 1480)):
    """An A5 work order with a cutting list and a thumbed corner."""
    rng = np.random.default_rng(seed)
    sheet = Image.new("L", shape[::-1], 255)
    pen = ImageDraw.Draw(sheet)
    write(pen, (90, 150), "WORK ORDER 2041", 118, 25)
    write(pen, (90, 270), "Harness 41-A   qty 24   station 3", 58, 60)
    rows = ("Lead", "Size", "Length", "Ends"), ("A", "10 mm2", "463", "HSG / RT-M8"), ("B", "10 mm2", "650", "FER / FER"), (
        "C", "10 mm2", "600", "FER / FER"), ("D", "10 mm2", "610", "FER / FER")
    for k, row in enumerate(rows):
        y = 420 + 120 * k
        pen.line((90, y + 60, 1390, y + 60), fill=120, width=4)
        for x, text in zip((100, 380, 700, 980), row):
            write(pen, (x, y), text, 62, 30 if k else 90)
    for k, text in enumerate(("1  Pick lead by the housing", "2  Check lock plate", "3  Lay on board, trunk first", "4  Tie at every peg")):
        y = 1150 + 125 * k
        pen.rectangle((100, y - 32, 164, y + 32), outline=60, width=5)
        write(pen, (200, y), text, 64, 45)
        if k < 2:  # ticked by hand
            pen.line((108, y, 128, y + 26, 176, y - 50), fill=90, width=10)
    pen.line([(900 + 5 * k, 1850 + 46 * np.sin(k / 3.1) * np.cos(k / 11)) for k in range(80)], fill=80, width=8)
    ink = np.asarray(sheet, np.float32)[..., None] / 255
    tone = 1 + 0.03 * cloud(shape, (4, 3), rng, 6) - 0.05 * step(0.8, 2.4, cloud(shape, (3, 3), rng, 6))
    return save(folder, "order", color=(0.03 + 0.62 * ink * np.array([1.0, 0.985, 0.94])) * tone[..., None])


def formboard(folder, routes, seed=24, shape=(2308, 4096)):
    """Full-size wiring drawing on a birch assembly board; ``routes`` are polylines in board metres."""
    rng = np.random.default_rng(seed)
    scale = shape[1] / BOARD[0]
    sheet = Image.new("L", shape[::-1], 255)
    pen = ImageDraw.Draw(sheet)

    def at(p):
        return p[0] * scale, shape[0] - p[1] * scale

    for k in range(1, 22):
        pen.line((*at((k * 0.05, 0)), *at((k * 0.05, BOARD[1]))), fill=228, width=2)
    for k in range(1, 12):
        pen.line((*at((0, k * 0.05)), *at((BOARD[0], k * 0.05))), fill=228, width=2)
    for k, route in enumerate(routes):
        pen.line([at(p) for p in route], fill=70, width=9, joint="curve")
        end = np.asarray(route[-1])
        x, y = at(end)
        pen.rectangle((x - 90, y - 60, x + 90, y + 60), outline=50, width=6)
        write(pen, (x, y), f"X{k + 1}", 64, 40, "mm")
        middle = np.mean([route[-2], route[-1]], 0)
        length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum() * 1000
        write(pen, (at(middle)[0] + 24, at(middle)[1] - 40), f"{length:.0f} +/-5", 46, 60)
    x, y = at((0.24, 0.125))
    pen.rectangle((x, y, x + 1060, y + 380), outline=50, width=5)
    write(pen, (x + 30, y + 70), "HARNESS 41-A", 92, 40)
    write(pen, (x + 30, y + 175), "Assembly board 1:1", 58, 60)
    write(pen, (x + 30, y + 265), "Lead A: 10 mm2 orange", 58, 60)
    for k in (1, 2):
        pen.line((x, y + 25 + k * 100, x + 1060, y + 25 + k * 100), fill=120, width=3)
    ink = np.asarray(sheet, np.float32)[..., None] / 255
    tone = 1 + 0.035 * cloud(shape, (3, 5), rng, 6) - 0.10 * scratches(shape, 240, 500, rng, width=2)
    return save(folder, "formboard", color=(0.03 + 0.60 * ink * np.array([1.0, 0.97, 0.88])) * tone[..., None])


def surroundings(folder, seed=25, shape=(512, 1024)):
    """Equirectangular workshop light for reflections: tall windows, tube lights, dark racks."""
    rng = np.random.default_rng(seed)
    up = np.linspace(90, -90, shape[0])[:, None]
    turn = np.linspace(-180, 180, shape[1])[None]
    room = mix(np.array([0.10, 0.095, 0.085]), np.array([0.42, 0.45, 0.48]), step(-30, 50, up)[..., None])
    room = np.broadcast_to(room, (*shape, 3)).copy()
    room *= 1 + 0.12 * cloud(shape, (4, 9), rng, 4)[..., None]
    for a, width in ((-150, 15), (-118, 15), (-86, 15), (20, 12)):
        pane = step(0, 1.5, width - abs(turn - a)) * step(0, 1.5, 24 - abs(up - 20))
        mullion = np.minimum(abs((turn - a) % 10 - 5), abs(up % 16 - 8))
        pane = pane * step(0.4, 0.9, mullion)
        room = mix(room, np.array([0.90, 0.96, 1.0]), pane[..., None])
    for a in (60, 75):
        tube = step(0, 1, 2.2 - abs(up - a)) * step(0, 6, 58 - abs((turn + 90) % 180 - 90))
        room = mix(room, np.array([1.0, 0.96, 0.88]), tube[..., None])
    return save(folder, "surroundings", color=room)
