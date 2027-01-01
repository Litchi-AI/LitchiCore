"""Deterministic wood, steel and paint maps written beside each render.

The offcut is evaluated as solid timber: one set of growth rings and knots is
cut by the top, the edges and the end, so grain meets at every arris. Arrays
are indexed [v, u] from v = 0 and use millimetres.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from demos.industrial.measure_board.scene import L, T, W
from demos.industrial.pull_nail.scene import NAIL

DATA = Path(__file__).resolve().parents[3] / "data/runtime/measure_board"
BENCH_SPAN = (1800.0, 1350.0)
# Position along the board, angle about the pith and taper of each branch.
KNOTS = ((72.0, 1.94, 0.105), (-137.0, 1.13, 0.045), (139.0, 0.72, 0.075))


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise(shape, sigma, seed):
    """Unit-variance noise with a separate feature size (pixels) on each axis."""
    size = [max(4, round(n / max(1.0, s))) for n, s in zip(shape, sigma, strict=True)]
    g = np.random.default_rng(seed).normal(size=size).astype("f")
    g = np.asarray(Image.fromarray(g).resize(shape[::-1], Image.Resampling.BICUBIC))
    return (g - g.mean()) / g.std()


def blend(rgb, colour, weight):
    return rgb + weight[..., None] * (np.asarray(colour, "f") - rgb)


def save(folder, name, rgb, height, pitch, rough):
    """Write the albedo, OpenGL normal and roughness set used by finishes.setup."""
    dv, du = np.gradient(height.astype("f"), pitch)
    n = np.dstack((-du, -dv, np.ones_like(du)))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    for kind, a in (("albedo", rgb), ("normal", n * 127.5 + 127.5), ("rough", rough * 255)):
        im = Image.fromarray(a[::-1].clip(0, 255).astype("uint8"))
        im.save(folder / f"{name}_{kind}.jpg", quality=95, subsampling=0)
    return str(folder / name)


def scratches(shape, count, reach, seed, angle=None, spread=np.pi):
    """Fine straight marks, as a 0-1 mask."""
    rng = np.random.default_rng(seed)
    im = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(im)
    for _ in range(count):
        p = rng.uniform(0, 1, 2) * shape[::-1]
        a = (0.0 if angle is None else angle) + rng.uniform(-spread, spread)
        q = p + reach * rng.uniform(0.15, 1.0) ** 2 * np.array([np.cos(a), np.sin(a)])
        draw.line((*p, *q), fill=int(rng.uniform(40, 255)), width=int(rng.choice([1, 1, 2])))
    return np.asarray(im, "f") / 255


def fingerprints(shape, count, pitch, seed):
    """Smudged whorls that only change gloss."""
    rng = np.random.default_rng(seed)
    v, u = np.mgrid[: shape[0], : shape[1]].astype("f") * pitch
    out = np.zeros(shape, "f")
    for _ in range(count):
        c = rng.uniform(0, 1, 2) * [v[-1, 0], u[0, -1]]
        a = rng.uniform(0, np.pi)
        x = (u - c[1]) * np.cos(a) + (v - c[0]) * np.sin(a)
        y = (v - c[0]) * np.cos(a) - (u - c[1]) * np.sin(a)
        pad = np.exp(-(((x / 9.5) ** 2 + (y / 6.8) ** 2) ** 2))
        ridge = 0.5 + 0.5 * np.sin(13.0 * np.hypot(x * 0.8, y + 0.12 * x))
        out = np.maximum(out, pad * (0.45 + 0.55 * ridge) * rng.uniform(0.4, 1.0))
    return out


def timber(x, y, z):
    """Growth-ring darkness, knot, bark and knot-ring fields of the solid offcut."""
    dy = y - 9.0 - 2.4 * np.sin(x / 57.0)
    dz = z + 52.0 - 0.062 * x - 2.3 * np.sin(x / 44.0 + 0.8)
    a = np.arctan2(dz, dy)
    r = np.hypot(dy, dz) + 0.8 * np.sin(3 * a + x / 83.0) + 0.3 * np.sin(x / 19.0 + 6 * a)
    knot, bark, whorl = (np.zeros(np.shape(r), "f") for _ in range(3))
    for along, angle, taper in KNOTS:
        out = dy * np.cos(angle) + dz * np.sin(angle)
        q = np.hypot((x - along) * 0.78 - 0.2 * (out - 65), dz * np.cos(angle) - dy * np.sin(angle))
        size = taper * np.maximum(out, 1.0)
        turn = np.arctan2(dz * np.cos(angle) - dy * np.sin(angle), x - along)
        q *= 1 + 0.07 * np.sin(2 * turn + along) + 0.035 * np.sin(5 * turn + 2 * along)
        r = r + 1.25 * size * np.exp(-((q / (2.3 * size)) ** 2))
        inside = 1 - smooth(0.80, 1.12, q / size)
        knot = np.maximum(knot, inside)
        gap = 0.58 + 0.27 * np.sin(turn + along) + 0.15 * np.sin(3 * turn - along)
        crack = np.zeros(np.shape(r), "f")
        for at, reach, width in ((0.5, 0.78, 0.13), (-1.75, 0.52, 0.09), (2.55, 0.62, 0.08)):
            crack = np.maximum(crack, np.exp(-((turn - at - 0.12 * np.sin(1.1 * q + at)) * q / width) ** 2) * (q < reach * size))
        bark = np.maximum(bark, np.maximum(gap * np.exp(-(((q / size - 0.99) / 0.10) ** 2)), 0.9 * crack))
        # Branch wood is mostly dark toward an off-centre pith, with tight, broken rings.
        pith = np.hypot(q * np.cos(turn) - 0.22 * size, 1.25 * q * np.sin(turn) + 0.12 * size)
        fine = 0.5 + 0.5 * np.sin(9.5 * pith + 2.4 * np.sin(0.9 * pith + along) + 1.3 * np.sin(2 * turn))
        broken = 0.5 + 0.5 * np.sin(turn + 1.1 * pith + along)
        tone = 0.72 * np.clip(1.1 - pith / size, 0, 1) + 0.28 * fine * broken
        whorl = np.where(inside > 0, tone, whorl)
    rng = np.random.default_rng(611)
    edges = np.r_[0, np.cumsum(rng.uniform(1.1, 3.3, 120))]
    ring = np.interp(r, edges, np.arange(121))
    part = ring % 1
    late = smooth(0.30, 0.93, part) ** 1.5 * (1 - smooth(0.95, 1.0, part))
    late = late * rng.uniform(0.35, 1.0, 122)[ring.astype(int)]
    return late, knot, bark, whorl, r


def stain(late, knot, bark, whorl, r):
    rgb = np.empty((*late.shape, 3), "f")
    rgb[:] = [221.0, 184.0, 134.0]
    rgb = blend(rgb, [206.0, 156.0, 100.0], 0.7 * (1 - smooth(62, 82, r)))
    rgb = blend(rgb, [172.0, 108.0, 55.0], 0.78 * late * (1 - knot))
    rgb = blend(rgb, [146.0, 100.0, 62.0], 0.85 * knot)
    rgb = blend(rgb, [92.0, 57.0, 36.0], 0.60 * knot * whorl)
    return blend(rgb, [50.0, 32.0, 23.0], 0.82 * bark)


def board(folder):
    """Top and both edges on one unrolled chart, matching measure_board.stage."""
    shape = (2888, 6144)
    pitch = 366.0 / shape[1]
    x = ((np.arange(shape[1], dtype="f") + 0.5) / shape[1] - 0.5) * 366.0
    v = ((np.arange(shape[0], dtype="f") + 0.5) / shape[0] - 0.5) * 172.0
    x, v = np.meshgrid(x, v)
    edge = np.abs(v) > W / 2
    y = np.clip(v, -W / 2, W / 2)
    z = np.where(edge, W / 2 + T / 2 - np.abs(v), T / 2)
    fields = timber(x, y, z)
    late, knot, bark = fields[:3]
    rgb = stain(*fields)
    clear = 1 - 0.75 * knot
    fibre = noise(shape, (2, 260), 1) + 0.8 * noise(shape, (5, 900), 2) + 0.6 * noise(shape, (1, 60), 3)
    rgb *= 1 + (0.017 * fibre * clear + 0.012 * noise(shape, (2, 5), 11))[..., None]
    broad = noise(shape, (420, 1500), 4) + 0.6 * noise(shape, (90, 700), 5)
    rgb *= 1 + broad[..., None] * np.array([0.022, 0.034, 0.05], "f")
    # Resin canals follow the grain and gather in the dense late wood.
    canal = smooth(2.0, 2.9, noise(shape, (2, 34), 6) + 0.7 * late) * clear
    rgb = blend(rgb, [118.0, 70.0, 36.0], 0.62 * canal)
    grime = smooth(0.7, 2.2, noise(shape, (210, 330), 7) + 0.3 * noise(shape, (30, 60), 8))
    rgb = blend(rgb, [150.0, 118.0, 84.0], 0.22 * grime)
    height = 0.022 * late + 0.006 * fibre * clear - 0.05 * canal - 0.05 * bark
    height += 0.004 * np.sin(2 * np.pi * x / 5.3)
    # A squared pencil line and a cross tick locate the nail on the stock.
    grit = np.clip(0.75 + 0.5 * noise(shape, (2, 3), 9) + 0.25 * fibre, 0, 1)
    wander = 0.12 * np.sin(v / 13.0)
    line = np.exp(-(((x - NAIL - wander) / 0.30) ** 2)) * (v < W / 2)
    tick = np.exp(-(((v + 0.02 * (x - NAIL)) / 0.28) ** 2)) * (abs(x - NAIL) < 11)
    rgb = blend(rgb, [62.0, 60.0, 60.0], 0.50 * grit * np.maximum(line, 0.8 * tick))
    # Old tool marks away from the work: two stray hammer dents and handling scratches.
    for cx, cy, a0 in ((21.0, 27.0, 0.6), (-96.0, -24.0, 2.7)):
        d = np.hypot(x - cx, v - cy)
        turn = np.cos(np.arctan2(v - cy, x - cx) - a0)
        dent = np.exp(-(((d - 11.6) / 0.75) ** 2)) * smooth(-0.1, 0.9, turn)
        height -= 0.16 * dent
        rgb *= 1 - 0.06 * dent[..., None]
    nick = scratches(shape, 70, 900, 10, 0.2, 1.2)
    height -= 0.03 * nick
    rgb *= 1 - 0.10 * nick[..., None]
    rough = 0.60 - 0.13 * late - 0.16 * knot + 0.03 * fibre - 0.05 * grime
    return save(folder, "board", rgb, height, pitch, rough.clip(0.3, 0.85))


def end_grain(folder):
    shape = (670, 1974)
    y = ((np.arange(shape[1], dtype="f") + 0.5) / shape[1] - 0.5) * (W + 0.7)
    z = ((np.arange(shape[0], dtype="f") + 0.5) / shape[0] - 0.5) * (T + 0.5)
    y, z = np.meshgrid(y, z)
    late, knot, bark, whorl, r = timber(np.full_like(y, L / 2), y, z)
    rgb = stain(late, 0.4 * knot, 0.3 * bark, whorl, r) * [0.80, 0.77, 0.73]
    kerf = noise(shape, (400, 4), 21) + 0.5 * noise(shape, (300, 2), 22)
    pore = noise(shape, (2, 2), 23)
    check = np.exp(-(((y - 9 - 0.35 * (z + 52) + 0.4 * np.sin(z)) / 0.16) ** 2)) * smooth(2, 9, z)
    rgb *= (1 + 0.035 * kerf + 0.05 * pore)[..., None]
    rgb = blend(rgb, [44.0, 28.0, 18.0], 0.8 * check)
    height = 0.02 * kerf + 0.008 * pore - 0.25 * check
    return save(folder, "end", rgb, height, 0.05, np.full(shape, 0.78, "f"))


def benchtop(folder):
    """Laminated strips with open seams, tool scars, glue and swept sawdust."""
    shape = (3456, 4608)
    pitch = BENCH_SPAN[0] / shape[1]
    x = ((np.arange(shape[1], dtype="f") + 0.5) / shape[1] - 0.5) * BENCH_SPAN[0]
    y = ((np.arange(shape[0], dtype="f") + 0.5) / shape[0] - 0.5) * BENCH_SPAN[1]
    x, y = np.meshgrid(x, y)
    rng = np.random.default_rng(37)
    row = np.floor((y + 700) / 78.0).astype(int)
    local = (y + 700) % 78.0 - 39
    joint = rng.uniform(-500, 500, 40)[row]
    part = 2 * row + (x > joint)

    def each(a, b):
        return rng.uniform(a, b, 80)[part]

    lift = each(35, 120) + each(-0.05, 0.05) * x + 7 * np.sin(x / each(110, 220) + each(0, 6))
    r = np.hypot(local + each(-45, 45), lift) + 0.6 * np.sin(x / 31.0 + part)
    late = smooth(0.2, 0.95, (r / each(4.5, 8.5)) % 1) ** 1.6
    rgb = np.empty((*shape, 3), "f")
    rgb[:] = [136.0, 109.0, 82.0]
    rgb = blend(rgb, [101.0, 74.0, 51.0], 0.55 * late)
    rgb *= each(0.80, 1.14)[..., None]
    rgb *= 1 + each(-0.06, 0.06)[..., None] * np.array([-0.3, 0.2, 1.0], "f")
    fibre = noise(shape, (2, 90), 31) + 0.8 * noise(shape, (4, 260), 32)
    rgb *= (1 + 0.052 * fibre)[..., None]
    pore = smooth(1.7, 2.7, noise(shape, (1.5, 22), 33))
    rgb = blend(rgb, [70.0, 50.0, 36.0], 0.55 * pore)
    wear = noise(shape, (330, 520), 34) + 0.45 * noise(shape, (60, 110), 35)
    rgb = blend(rgb, [78.0, 62.0, 50.0], 0.46 * smooth(0.5, 2.0, wear))
    rgb = blend(rgb, [170.0, 141.0, 108.0], 0.32 * smooth(0.6, 2.2, -wear))
    seam = np.exp(-(((39 - abs(local)) / 0.55) ** 2))
    seam = np.maximum(seam, np.exp(-(((x - joint) / 0.5) ** 2)))
    rgb = blend(rgb, [24.0, 16.0, 12.0], 0.85 * seam)
    cut = scratches(shape, 420, 420, 36, 0.35, 1.0)
    fresh = scratches(shape, 170, 260, 38)
    rgb = blend(rgb, [47.0, 31.0, 22.0], 0.42 * cut)
    rgb = blend(rgb, [193.0, 153.0, 110.0], 0.36 * fresh)
    # A mug ring, dried glue and the pale dust that a brush leaves in the seams.
    cup = np.hypot(x - 262, y + 96)
    ring = np.exp(-(((cup - 39) / 1.7) ** 2)) * smooth(-1.6, 0.9, noise(shape, (90, 90), 39))
    rgb = blend(rgb, [44.0, 28.0, 20.0], 0.6 * ring)
    glue = np.zeros(shape, "f")
    for cx, cy, s in ((-262, 142, 9), (-243, 151, 5), (386, -122, 7), (371, -108, 3.5), (590, 60, 8)):
        glue = np.maximum(glue, 1 - smooth(0.8, 1.05, np.hypot(x - cx, (y - cy) * 1.25) / s))
    rgb = blend(rgb, [196.0, 176.0, 132.0], 0.62 * glue)
    dust = noise(shape, (170, 260), 40) + 0.55 * noise(shape, (26, 40), 41) + 1.5 * seam
    speck = np.random.default_rng(42).random(shape)
    dust = (speck < 0.30 * smooth(0.7, 2.5, dust) + 0.004).astype("f")
    rgb = blend(rgb, [214.0, 176.0, 124.0], 0.62 * dust)
    height = 0.02 * fibre - 0.05 * late - 0.10 * pore - 0.55 * seam - 0.16 * cut - 0.07 * fresh
    height += 0.35 * glue + 0.09 * dust
    rough = 0.50 + 0.04 * fibre + 0.07 * smooth(0, 2, -wear) - 0.09 * smooth(0.4, 2, wear)
    rough = rough + 0.18 * seam + 0.25 * dust - 0.24 * glue + 0.06 * cut - 0.12 * ring
    return save(folder, "bench", rgb, height, pitch, rough.clip(0.24, 0.9))


def steel(folder, name, tone, rough, seed, *, scale=0.04, marks=260, prints=9):
    """Satin steel with a drawn finish, rubbed scratches and handled gloss."""
    shape = (1024, 1024)
    cloud = noise(shape, (210, 330), seed) + 0.35 * noise(shape, (12, 90), seed + 1)
    grit = noise(shape, (2, 2), seed + 2) + 0.9 * noise(shape, (1.5, 60), seed + 5)
    mark = scratches(shape, marks, 240, seed + 3, 0.5, 0.7)
    print_ = fingerprints(shape, prints, 0.11, seed + 4)
    shade = 1 + scale * cloud + 0.35 * scale * grit + 0.10 * mark
    rgb = np.asarray(tone, "f") * shade[..., None]
    rgb = blend(rgb, [70.0, 52.0, 40.0], 0.12 * smooth(1.3, 2.6, cloud))
    gloss = rough + 0.022 * cloud + 0.016 * grit - 0.05 * mark + 0.13 * print_
    return save(folder, name, rgb, 0.0035 * grit - 0.005 * mark, 0.11, gloss.clip(0.12, 0.8))


def shell(folder):
    """Handled white lacquer: faint orange peel, dust and dull prints."""
    shape = (2048, 2048)
    cloud = noise(shape, (260, 260), 71) + 0.5 * noise(shape, (60, 60), 72)
    peel = noise(shape, (6, 6), 73)
    mark = scratches(shape, 110, 170, 74)
    rgb = np.array([176.0, 178.0, 177.0], "f") * (1 + 0.022 * cloud)[..., None]
    rgb = blend(rgb, [118.0, 108.0, 94.0], 0.20 * smooth(0.9, 2.4, cloud))
    rgb = blend(rgb, [112.0, 108.0, 102.0], 0.28 * mark)
    gloss = 0.31 + 0.035 * cloud + 0.17 * fingerprints(shape, 26, 0.147, 75) + 0.1 * mark
    return save(folder, "shell", rgb, 0.0035 * peel, 0.147, gloss.clip(0.25, 0.7))


def mat(folder):
    """Self-healing mat, chalky with old knife lines."""
    shape = (1536, 1536)
    cloud = noise(shape, (210, 210), 111) + 0.5 * noise(shape, (40, 40), 112)
    grit = noise(shape, (2, 2), 113)
    cut = np.maximum(scratches(shape, 90, 900, 114, 0.0, 0.05), scratches(shape, 70, 700, 115))
    rgb = np.array([50.0, 78.0, 71.0], "f") * (1 + 0.07 * cloud + 0.035 * grit)[..., None]
    rgb = blend(rgb, [118.0, 134.0, 124.0], 0.30 * cut + 0.10 * smooth(0.5, 2.2, cloud))
    gloss = 0.62 + 0.04 * cloud + 0.1 * cut
    return save(folder, "mat", rgb, 0.012 * grit - 0.05 * cut, 0.28, gloss.clip(0.4, 0.9))


def zinc(folder):
    """Hot-dip spangle, kept fine enough for a 3 mm shank."""
    shape = (512, 512)
    rng = np.random.default_rng(81)
    v, u = np.mgrid[:512, :512]
    cell = cKDTree(rng.uniform(0, 512, (900, 2))).query(np.c_[v.ravel(), u.ravel()])[1]
    tone = rng.uniform(0.90, 1.07, 900)[cell].reshape(shape).astype("f")
    drawn = noise(shape, (90, 2), 82)
    rgb = np.array([204.0, 207.0, 208.0], "f") * (tone * (1 + 0.05 * drawn))[..., None]
    return save(folder, "zinc", rgb, 0.003 * drawn, 0.06, (0.42 - 0.3 * (tone - 0.90)).clip(0.2, 0.8))


def cap(folder):
    """Cold-formed waffle of a framing nail, bright only where a face has struck it."""
    n = 1024
    y, x = (np.mgrid[:n, :n].astype("f") + 0.5) / n * 9.6 - 4.8
    r = np.hypot(x, y)
    a, b = (x + y) * np.sqrt(0.5), (y - x) * np.sqrt(0.5)
    pitch = 1.30
    groove = np.minimum(*(abs((c / pitch) % 1 - 0.5) * pitch for c in (a, b)))
    crest = smooth(0.07, 0.24, groove) * (1 - smooth(4.05, 4.2, r))
    rim = smooth(4.2, 4.4, r)
    struck = (1 - smooth(0.6, 3.6, np.hypot(x - 0.7, y + 0.4))) * crest
    dirt = noise((n, n), (90, 90), 91)
    rgb = np.empty((n, n, 3), "f")
    rgb[:] = [68.0, 67.0, 65.0]
    rgb = blend(rgb, [172.0, 175.0, 175.0], np.maximum(crest, rim) * (0.92 + 0.05 * dirt))
    rgb = blend(rgb, [226.0, 225.0, 219.0], 0.8 * struck)
    height = 0.20 * np.maximum(crest, rim)
    gloss = 0.62 - 0.26 * np.maximum(crest, rim) - 0.12 * struck
    return save(folder, "cap", rgb, height, 9.6 / n, gloss)


def paint(folder):
    """Brushed sage paint on the boarded wall, chipped and dirty near the bench."""
    shape = (1536, 1536)
    brush = noise(shape, (260, 3), 101)
    cloud = noise(shape, (240, 170), 102) + 0.5 * noise(shape, (40, 40), 103)
    rgb = np.array([80.0, 94.0, 89.0], "f") * (1 + 0.03 * brush + 0.055 * cloud)[..., None]
    rgb = blend(rgb, [58.0, 54.0, 46.0], 0.4 * smooth(0.8, 2.4, cloud))
    chip = smooth(2.35, 2.5, noise(shape, (12, 7), 104) + 0.45 * cloud)
    rgb = blend(rgb, [118.0, 94.0, 68.0], 0.8 * chip)
    height = 0.03 * brush - 0.3 * chip
    return save(folder, "paint", rgb, height, 0.7, (0.55 + 0.03 * brush + 0.2 * chip).clip(0, 1))


def photo(folder, name, source, tone, rough, figure):
    """Keep the figure of a shared scanned wood and move it to a target tone and contrast."""
    rgb = np.asarray(Image.open(DATA / f"{source}_albedo.jpg").convert("RGB"), "f")
    if rgb.shape[0] < 0.75 * rgb.shape[1]:
        rgb = np.vstack((rgb, rgb[::-1]))
    grey = rgb.mean(axis=2)
    hue = 0.2 * rgb / rgb.mean(axis=(0, 1)) + 0.8 * (grey / grey.mean())[..., None]
    gloss = rough - 0.0006 * (grey - grey.mean())
    return save(folder, name, hue**figure * np.asarray(tone, "f"), 0.004 * grey, 0.49, gloss)


def build(folder):
    folder.mkdir()
    return {
        "board": board(folder),
        "end": end_grain(folder),
        "bench": benchtop(folder),
        "forged": steel(folder, "forged", [118.0, 117.0, 114.0], 0.37, 50, scale=0.05),
        "polished": steel(folder, "polished", [196.0, 194.0, 188.0], 0.22, 60, scale=0.025, marks=360),
        "plate": steel(folder, "plate", [153.0, 148.0, 139.0], 0.40, 120, scale=0.03, marks=150, prints=0),
        "shell": shell(folder),
        "mat": mat(folder),
        "zinc": zinc(folder),
        "cap": cap(folder),
        "paint": paint(folder),
        "ply": photo(folder, "ply", "oak", [150.0, 122.0, 88.0], 0.62, 0.55),
        "curl": photo(folder, "curl", "oak", [214.0, 180.0, 134.0], 0.60, 0.5),
        "pine": photo(folder, "pine", "oak", [172.0, 137.0, 95.0], 0.60, 0.85),
        "walnut": photo(folder, "walnut", "bench", [122.0, 88.0, 61.0], 0.42, 0.8),
    }
