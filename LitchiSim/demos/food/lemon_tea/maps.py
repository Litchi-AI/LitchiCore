"""Procedural photographs: lemon skin and flesh, worn steel, a used board, glazed tile.

Every map is deterministic and optical only. Heights are authored in millimetres and turned into
tangent-space normals with the texel size of the surface that carries them.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from litchisim.core.demo_registry import repository_root
from litchisim.render.finish import normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep, unit

from .fruit import RADIUS

JOINTS = (0.914, 0.706, 0.371, 0.916, 0.693, 0.374, 0.135, 0.965, 0.394)  # board ends in the scan, per column
FLOOR = repository_root() / "data/runtime/sets/home_rooms/textures/wood_floor"


def save(path, color):
    """Write an image whose colours are given as 0..255 sRGB."""
    save_map(path, color / 255)


def mix(a, b, w):
    a, b = np.asarray(a, "f"), np.asarray(b, "f")
    return a + (b - a) * np.clip(w, 0, 1)[..., None]


def step(x, lo, hi):
    return smoothstep((x - lo) / (hi - lo))


def noise(rng, shape, sigma):
    """Unit-variance tileable noise; broad fields are filtered on a coarser grid."""
    sigma = np.broadcast_to(np.asarray(sigma, float), 2)
    scale = np.maximum(1, (sigma / 4).astype(int))
    small = [max(8, int(np.ceil(n / k))) for n, k in zip(shape, scale, strict=True)]
    f = gaussian_filter(rng.standard_normal(small, "f"), sigma * small / np.array(shape), mode="wrap")
    if tuple(small) != tuple(shape):
        grid = np.meshgrid(*[np.arange(n) * s / n for n, s in zip(shape, small, strict=True)], indexing="ij")
        f = map_coordinates(f, grid, order=1, mode="grid-wrap")
    return (f - f.mean()) / f.std()


def scatter(count, seed):
    """Jittered spiral points on the fruit's ellipsoid, in mm."""
    rng = np.random.default_rng(seed)
    z = 1 - (2 * np.arange(count) + 1) / count
    a = np.arange(count) * np.pi * (3 - np.sqrt(5))
    q = np.sqrt(1 - z * z)
    p = np.c_[z, q * np.cos(a), q * np.sin(a)] + rng.normal(0, 0.95 / np.sqrt(count), (count, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True) * RADIUS * 1e3


def zest(d, seed=231):
    """Peel over (angle, long axis): oil glands at their real 1.2 mm spacing, stem scar, wax."""
    h, w = 1024, 2048
    rng = np.random.default_rng(seed)
    x = (0.5 - (np.arange(h) + 0.5) / h) / 0.49
    x = np.clip(x, -0.9995, 0.9995)[:, None]
    a = ((np.arange(w) + 0.5) / w - 0.5)[None] * 2 * np.pi
    q = np.sqrt(1 - x * x)
    r = RADIUS * 1e3
    p = np.stack(np.broadcast_arrays(x * r[0], q * np.cos(a) * r[1], q * np.sin(a) * r[2]), -1)
    flat = p.reshape(-1, 3)

    def field(count, s, k=8):
        dist, i = cKDTree(scatter(count, seed + s)).query(flat, k=k, workers=16)
        value = np.random.default_rng(seed + s).standard_normal(count)[i]
        weight = np.exp(-2.2 * (dist / dist[:, 3:4]) ** 2)
        f = ((value * weight).sum(1) / weight.sum(1)).reshape(h, w)
        return (f - f.mean()) / f.std()

    glands = scatter(7000, seed + 1)
    depth = np.random.default_rng(seed).uniform(0.45, 1.0, len(glands))
    width = np.random.default_rng(seed + 9).uniform(0.22, 0.40, len(glands))
    dist, i = cKDTree(glands).query(flat, k=2, workers=16)
    pit = (depth[i[:, 0]] * np.exp(-((dist[:, 0] / width[i[:, 0]]) ** 2))).reshape(h, w)
    crown = np.clip((dist[:, 1] - dist[:, 0]).reshape(h, w) / 0.8, 0, 1)
    lump, swell, cloud = field(1500, 2), field(260, 3), field(60, 4)
    stem = np.hypot(p[..., 1], p[..., 2]) * np.where(p[..., 0] > 0, 1, 9) + 0.5 * lump
    calyx = step(2.6 - stem, 0, 0.5)
    collar = np.exp(-(((stem - 3.6) / 1.3) ** 2))
    height = -0.085 * pit + 0.030 * crown + 0.055 * lump + 0.10 * swell + 0.25 * calyx - 0.30 * collar

    tone = 0.5 + 0.13 * cloud + 0.10 * swell + 0.05 * lump
    col = mix([244, 204, 30], [255, 232, 76], tone)
    tip = step(np.abs(x) + 0.03 * cloud, 0.72, 1.0) * np.ones_like(a)
    col = mix(col, [218, 206, 62], 0.55 * tip)
    col = mix(col, [214, 158, 16], 0.50 * pit)
    col = mix(col, [254, 228, 96], 0.22 * crown * (1 - pit))
    scuff = step(field(900, 5) + 0.8 * field(40, 6), 2.9, 3.7)
    col = mix(col, [196, 154, 76], 0.4 * scuff)
    col = mix(col, [112, 106, 44], 0.9 * calyx)
    save(d / "zest.png", col)
    around = 2 * np.pi * np.maximum(q, 0.06) * (r[1] + r[2]) / 2 / w        # mm per texel, along and across the fruit
    along = np.hypot(r[0] * q, r[1] * np.abs(x)) / 0.49 / h
    slope_s = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / 2 / around
    slope_t = np.gradient(height, axis=0) / along
    save_map(d / "zest_n.png", 0.5 + 0.5 * unit(np.dstack([-slope_s, slope_t, np.ones_like(height)])))
    wax = 0.30 + 0.05 * field(500, 7) + 0.22 * pit + 0.18 * scuff + 0.3 * calyx
    save_map(d / "zest_r.png", np.clip(wax, 0.16, 0.8))


def pulp(d, seed=77):
    """A wet equatorial section: ten unequal segments, radial juice sacs, pith and a thin zest rim."""
    n = 2048
    rng = np.random.default_rng(seed)
    t = (np.arange(n) + 0.5) / n * 2.08 - 1.04
    x, y = np.meshgrid(t, -t)
    fine, soft, broad = (noise(rng, (n, n), s) for s in (1.1, 7, 60))
    r = np.hypot(x, y)
    a = np.arctan2(y - 0.012, x + 0.015) + 0.022 * broad * r
    size = rng.uniform(0.84, 1.16, 10)
    edge = np.r_[0, np.cumsum(size)] / size.sum() * 2 * np.pi - np.pi
    k = np.clip(np.searchsorted(edge, a, "right") - 1, 0, 9)
    lo, hi = a - edge[k], edge[k + 1] - a
    side = np.minimum(lo, hi)
    wall = r * np.sin(np.minimum(side, np.pi / 2))
    outer = 0.865 + np.array(rng.normal(0, 0.012, 10))[k] + 0.006 * soft + 0.010 * broad
    s = 0.055
    inset = -s * np.log(np.exp(-wall / s) + np.exp(-(outer - r) / s) + np.exp(-(r - 0.075) / s))
    flesh = step(inset + 0.0015 * soft, 0.006, 0.020)

    # Juice sacs hang from the outer wall and taper to the core: a Voronoi partition stretched
    # along each segment's own axis.
    centre = 0.5 * (edge[k] + edge[k + 1])
    across = r * np.sin(a - centre) / np.maximum(0.35, r) ** 0.45
    along = r * np.cos(a - centre)
    u = np.stack([across / 0.034 + 100 * k, along / 0.21 + 0.10 * soft], -1).reshape(-1, 2)
    seeds = np.vstack([np.c_[rng.uniform(-15, 15, 330) + 100 * j, rng.uniform(-0.5, 5.5, 330)] for j in range(10)])
    dist, i = cKDTree(seeds).query(u, k=2, workers=16)
    gap = (dist[:, 1] - dist[:, 0]).reshape(r.shape)
    dome = np.sqrt(np.clip(gap / 0.95, 0, 1))
    tint = rng.standard_normal(len(seeds))[i[:, 0]].reshape(r.shape)
    streak = noise(rng, (n, n), 2.2)

    col = mix([214, 172, 34], [248, 221, 92], 0.48 + 0.16 * tint + 0.10 * broad + 0.05 * streak)
    col = mix(col, [253, 242, 178], 0.75 * (1 - step(gap, 0.03, 0.30)))
    pith = mix([240, 232, 196], [253, 250, 236], 0.55 + 0.12 * soft + 0.12 * broad)
    skin = mix([238, 226, 170], [251, 247, 224], 0.5 + 0.2 * soft)
    web = mix(pith, skin, step(outer - r, 0.02, 0.07))
    col = mix(web, col, flesh)
    zestline = step(r + 0.004 * soft, 0.955, 0.985)
    col = mix(col, mix([232, 180, 26], [248, 214, 60], 0.5 + 0.2 * soft), zestline)
    height = flesh * (0.20 * dome - 0.10) + 0.05 * (1 - flesh) + 0.012 * fine + 0.02 * soft
    rough = 0.55 - 0.36 * flesh + 0.02 * fine + 0.05 * (1 - dome) * flesh
    for angle, radius, length in [(0.62, 0.36, 0.115), (-2.05, 0.40, 0.105)]:
        along = x * np.cos(angle) + y * np.sin(angle) - radius
        off = -x * np.sin(angle) + y * np.cos(angle)
        e = (along / length) ** 2 + (off / (0.052 * np.clip(0.75 + 2.2 * along, 0.2, 1.2))) ** 2
        col = mix(col, [204, 170, 92], step(1.28 - e, 0, 0.25))
        col = mix(col, mix([232, 214, 160], [250, 240, 206], 0.5 + 0.25 * soft), step(1 - e, 0, 0.2))
        height = np.maximum(height, 0.55 * np.sqrt(np.clip(1 - e, 0, 1)))
        rough = np.where(e < 1, 0.28, rough)
    save(d / "pulp.png", col)
    save_map(d / "pulp_n.png", normal_map(height, 2.08 * 21.5 / n))
    save_map(d / "pulp_r.png", np.clip(rough, 0.07, 0.7))


def brushed(d, name, n, metres, seed, *, grain, wear=1.0, drops=0, fibre=0.02):
    """Tileable satin steel, grain along s: polishing lines, stray scratches, wiped film, dried drops."""
    rng = np.random.default_rng(seed)
    lines = 0.55 * noise(rng, (n, n), (0.55, n / 14)) + 0.45 * noise(rng, (n, n), (1.3, n / 5))
    film = 0.5 * noise(rng, (n, n), (n / 45, n / 24)) + 0.6 * noise(rng, (n, n), n / 18)
    canvas = Image.new("L", (n, n))
    draw = ImageDraw.Draw(canvas)
    px = n / metres
    for _ in range(int(900 * wear * metres**2 / 0.64)):
        p = rng.uniform(0, n, 2)
        angle = rng.normal(0, 0.5) if rng.random() < 0.45 else rng.uniform(-np.pi, np.pi)
        length, bend = rng.gamma(2.0, 0.022) * px, rng.normal(0, 0.7)
        u = np.linspace(0, 1, 12)
        path = np.c_[np.cos(angle + bend * u), np.sin(angle + bend * u)].cumsum(0) * length / 12 + p
        draw.line([tuple(q) for q in path], fill=int(rng.uniform(40, 220)), width=1)
    scratch = np.asarray(canvas, "f") / 255
    rings = Image.new("L", (n, n))
    draw = ImageDraw.Draw(rings)
    for _ in range(drops):
        c, rad = rng.uniform(0, n, 2), rng.gamma(2.2, 0.0013) * px
        level = int(rng.uniform(50, 170))
        draw.ellipse([*(c - rad), *(c + rad)], outline=level, fill=level // 4, width=max(1, int(0.0006 * px)))
    rings = np.asarray(rings.filter(ImageFilter.GaussianBlur(0.0004 * px)), "f") / 255
    rough = grain + fibre * lines + 0.035 * film * wear + 0.24 * scratch + 0.24 * rings
    save_map(d / f"{name}_r.png", np.clip(rough, 0.10, 0.75))
    tone = 206 + 120 * fibre * lines - 5 * film * wear - 10 * rings + 10 * scratch
    save(d / f"{name}.png", tone[..., None] * np.array([1.0, 1.0, 0.992]))
    save_map(d / f"{name}_n.png", normal_map(0.03 * fibre * lines - 0.004 * scratch, 1000 * metres / n, wrap=True))


def staves(rng, shape, px, width=0.058):
    """Colour and relief of edge-glued staves cut from the scanned oak floor (Poly Haven, CC0)."""
    ny, nx = shape
    scan = [np.asarray(Image.open(FLOOR / f"wood_floor_{k}_2k.jpg").convert("RGB"), "f") for k in ("diff", "rough")]
    plank = scan[0].shape[1] / 9
    color, rough = np.zeros((ny, nx, 3), "f"), np.zeros((ny, nx), "f")
    count = int(np.ceil(ny / (width * px)))
    joint = np.zeros((ny, nx), "f")
    for k in range(count):
        a, b = int(k * width * px), min(ny, int((k + 1) * width * px))
        column = int(rng.integers(9))
        x0, x1 = int((column + 0.05) * plank), int((column + 0.95) * plank)
        span = int((x1 - x0) * nx / (width * px))
        top = int(JOINTS[column] * scan[0].shape[0]) + 12 + int(rng.integers(0, max(1, scan[0].shape[0] - span - 24)))
        rows = (top + np.arange(span)) % scan[0].shape[0]
        for source, target in zip(scan, (color, rough), strict=True):
            cut = np.rot90(source[rows][:, x0:x1].clip(0, 255).astype("uint8"))
            part = np.asarray(Image.fromarray(cut).resize((nx, b - a), Image.LANCZOS), "f")
            target[a:b] = part if target.ndim == 3 else part[..., 0]
        # Keep the scan's figure but calm it: a chopping block is maple or beech, not an oak floor.
        figure = color[a:b] / color[a:b].mean((0, 1))
        pores = noise(rng, (b - a, nx), (0.8, 26)) * 0.016 + noise(rng, (b - a, nx), (5, 260)) * 0.022
        color[a:b] = (0.45 + 0.55 * figure + pores[..., None]) * np.array([190, 152, 110]) * (1 + rng.normal(0, 0.055))
        joint[max(0, a - 1) : a + 1] = 1
    return color, rough / 255, joint


def board(d, seed=23491):
    """Edge-glued hardwood: grain along x, knife scores along the blade, juice left by the last fruit."""
    nx, ny = 2048, 1676
    rng = np.random.default_rng(seed)
    y, x = np.meshgrid(np.linspace(0.176, -0.176, ny), np.linspace(-0.215, 0.215, nx), indexing="ij")
    score = Image.new("L", (nx, ny))
    draw = ImageDraw.Draw(score)
    px = nx / 0.43
    for i in range(1300):
        c = np.array([rng.normal(0.50, 0.15) * nx, rng.normal(0.5, 0.17) * ny])
        angle = np.pi / 2 + (rng.normal(0, 0.16) if i % 5 else rng.normal(0.9, 0.5))
        reach = rng.gamma(2.2, 0.016) * px / 2
        s = np.array([np.cos(angle), np.sin(angle)]) * reach
        draw.line([tuple(c - s), tuple(c + s)], fill=int(rng.uniform(30, 190)), width=1 + (i % 9 == 0))
    score = np.asarray(score, "f") / 255
    cloud, fine = noise(rng, (ny, nx), 90), noise(rng, (ny, nx), 1.0)
    use = np.exp(-(((x - 0.005) / 0.085) ** 2) - ((y - 0.0) / 0.075) ** 2)
    col, grain, joint = staves(rng, (ny, nx), px)
    col = mix(col, col * 0.45, joint)
    col = mix(col, [214, 182, 140], 0.25 * use * (1 + 0.4 * cloud))
    col = mix(col, [232, 208, 172], (0.40 + 0.45 * use) * score)
    blot = noise(rng, (ny, nx), 24) + 0.5 * noise(rng, (ny, nx), 9)
    rim = np.minimum(0.215 - np.abs(x), 0.176 - np.abs(y)) + 0.0012 * blot
    col = mix(col, [222, 194, 154], 0.5 * step(0.006 - rim, 0, 0.005))
    near = np.exp(-(((x + 0.012) / 0.062) ** 2) - ((y + 0.006) / 0.046) ** 2)
    damp = step(2.2 * near + 0.42 * blot, 0.35, 1.55) * step(near, 0.01, 0.25)
    wet = step(2.2 * near + 0.42 * blot, 1.15, 1.75) * step(near, 0.01, 0.25)
    drops = np.zeros_like(x)
    for _ in range(45):
        c = rng.normal([0.0, -0.004], [0.052, 0.045])
        rad = rng.gamma(2.0, 0.00055) + 0.0005
        drops = np.maximum(drops, 1 - ((x - c[0]) ** 2 + (y - c[1]) ** 2) / rad**2)
    bead = np.clip(drops, 0, 1)
    wet = np.maximum(wet, step(bead, 0, 0.1))
    col = mix(col, col * np.array([0.83, 0.80, 0.73]), np.maximum(damp, wet))
    save(d / "board.png", col)
    rough = 0.50 + 0.30 * (grain - grain.mean()) + 0.03 * cloud + 0.10 * score
    save_map(d / "board_r.png", np.clip(rough - 0.10 * damp - 0.17 * wet, 0.10, 0.85))
    wood = 0.006 * fine - 0.040 * gaussian_filter(score, 0.6) - 0.05 * joint + 0.0009 * gaussian_filter(col.mean(-1), 0.8)
    relief = (1 - 0.8 * wet) * wood + 0.06 * gaussian_filter(wet, 5) + 0.30 * np.sqrt(bead)
    save_map(d / "board_n.png", normal_map(relief, 1000 / px))
    side, _, _ = staves(rng, (256, nx), px)
    save(d / "stave.png", side)
    # End grain: growth rings of each stave, cut across.
    h, w = 256, 1676
    yy, xx = np.mgrid[0:h, 0:w] / px
    k = (xx / 0.058).astype(int)
    cx, cy = rng.uniform(-0.03, 0.09, k.max() + 1)[k], rng.uniform(-0.16, -0.05, k.max() + 1)[k]
    ring = np.hypot(xx - k * 0.058 - cx, yy - cy) + 0.0005 * noise(rng, (h, w), 14)
    saw = (ring / 0.0024 + 0.06 * noise(rng, (h, w), 30)) % 1.0
    tone = 0.80 + 0.11 * saw + 0.03 * noise(rng, (h, w), 0.8) + rng.normal(0, 0.11, k.max() + 1)[k]
    tone *= 1 - 0.4 * (np.minimum(xx % 0.058, 0.058 - xx % 0.058) < 0.0003)
    save(d / "endgrain.png", tone[..., None] * np.array([166, 126, 84]))


def tiles(d, name, tones, grout, seed, across=10, down=10):
    """Hand-glazed wall tile: per-tile tone and tilt, pooled glaze, soft edges, sanded joints."""
    n, joint = 2048, 0.014
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid((np.arange(n) + 0.5) / n * across, (np.arange(n) + 0.5) / n * down)
    i, j = gx.astype(int), gy.astype(int)
    u, v = gx - i, gy - j
    aspect = across / down
    e = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v) * aspect)
    face = step(e, joint, joint + 0.012)
    pick = rng.random((down, across))[j, i]
    ripple, speck = noise(rng, (n, n), n / across / 5), noise(rng, (n, n), 1.0)
    col = mix(tones[0], tones[1], pick * 0.75 + 0.10 * ripple + 0.12)
    col = mix(col, np.asarray(tones[0]) * 0.82, 0.55 * np.exp(-((e - joint) / 0.05) ** 2))
    col = mix(np.asarray(grout) + 7 * speck[..., None], col, face)
    tilt = rng.normal(0, 0.16, (2, down, across))[:, j, i]
    glaze = 0.035 * ripple + tilt[0] * u + tilt[1] * v
    height = 0.9 * step(e, 0.8 * joint, joint + 0.055) + face * glaze + 0.05 * speck * (1 - face)
    save(d / f"{name}.png", col)
    save_map(d / f"{name}_n.png", normal_map(height, 1000 / n, wrap=True))
    save_map(d / f"{name}_r.png", np.clip(0.72 - 0.62 * face + 0.015 * ripple, 0.05, 0.9))


def touch(d, name, base, seed, n=1024):
    """Roughness of handled plastic over a 0.3 m tile: wipe arcs, finger smears, fine rubs."""
    rng = np.random.default_rng(seed)
    f = base + 0.035 * noise(rng, (n, n), 60) + 0.02 * noise(rng, (n, n), (3, 40)) + 0.012 * noise(rng, (n, n), 1)
    canvas = Image.new("L", (n, n))
    draw = ImageDraw.Draw(canvas)
    for _ in range(130):
        p = rng.uniform(0, n, 2)
        s = rng.normal(0, 26, 2)
        draw.line([tuple(p - s), tuple(p + s)], fill=int(rng.uniform(30, 160)), width=1)
    for _ in range(26):
        p, rad = rng.uniform(0, n, 2), rng.uniform(13, 24)
        draw.ellipse([p[0] - rad, p[1] - rad * 1.3, p[0] + rad, p[1] + rad * 1.3], fill=int(rng.uniform(30, 90)))
    marks = np.asarray(canvas.filter(ImageFilter.GaussianBlur(1.6)), "f") / 255
    save_map(d / f"{name}_r.png", np.clip(f + 0.16 * marks, 0.08, 0.85))


def plaster(d, name, tone, seed, n=1024):
    rng = np.random.default_rng(seed)
    broad, roll = noise(rng, (n, n), 120), noise(rng, (n, n), 3)
    save(d / f"{name}.png", np.asarray(tone) * (1 + 0.012 * broad + 0.006 * roll)[..., None])
    save_map(d / f"{name}_n.png", normal_map(0.05 * roll, 1500 / n, wrap=True))


def cup_print(d, w=2048, h=512):
    """Paper cup wrap: white board, a green foot and lemon slices. No words, no brand."""
    img = Image.new("RGB", (w, h), (246, 244, 236))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, int(h * 0.80), w, h], fill=(34, 104, 66))
    draw.rectangle([0, int(h * 0.765), w, int(h * 0.782)], fill=(34, 104, 66))
    for k in range(6):
        centre = np.array([(k + 0.5) * w / 6, h * 0.40] * 2)
        rind, pith, flesh = (centre + r * np.array([-1, -1, 1, 1]) for r in (104, 93.6, 86.32))
        draw.ellipse([*rind], fill=(242, 196, 38))
        draw.ellipse([*pith], fill=(252, 248, 226))
        for start in range(4, 360, 45):
            draw.pieslice([*flesh], start, start + 37, fill=(250, 218, 90))
    img.filter(ImageFilter.GaussianBlur(0.7)).save(d / "cup.png")


def street(d, w=2048, h=1024, seed=12):
    """Daylight beyond the shop front: bright paving, planting and a shaded arcade, out of focus."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, h)[:, None] * np.ones((1, w))
    col = mix([214, 226, 236], [246, 244, 236], step(y, 0.0, 0.45))
    far = step(noise(rng, (h, w), (170, 60)) * 0.12 + y, 0.22, 0.26) * step(0.72 - y, 0, 0.04)
    col = mix(col, mix([150, 140, 126], [226, 214, 194], 0.5 + 0.3 * noise(rng, (h, w), (90, 40))), far)
    leaf = noise(rng, (h, w), 34) + 0.8 * noise(rng, (h, w), 11) + 2.2 * noise(rng, (h, w), (260, 190))
    canopy = step(leaf - 5 * np.abs(y - 0.36), -0.6, 0.6)
    col = mix(col, mix([40, 74, 28], [156, 190, 84], 0.45 + 0.28 * noise(rng, (h, w), 13)), 0.92 * canopy)
    ground = step(y, 0.70, 0.73)
    col = mix(col, mix([176, 168, 156], [232, 226, 214], 0.5 + 0.25 * noise(rng, (h, w), (8, 120))), ground)
    save(d / "street.png", gaussian_filter(col, (5, 5, 0)))


def build(d):
    """Write every texture into the folder ``d``."""
    d.mkdir(parents=True, exist_ok=True)
    zest(d)
    pulp(d)
    board(d)
    brushed(d, "counter", 4096, 0.9, 3, grain=0.32, drops=170)
    brushed(d, "steel", 2048, 0.3, 4, grain=0.23, wear=0.15, drops=8, fibre=0.008)
    brushed(d, "edge", 1024, 0.3, 9, grain=0.13, wear=0.06, fibre=0.006)
    tiles(d, "green", ([18, 62, 44], [50, 116, 84]), [150, 152, 142], 6, across=16, down=5)
    tiles(d, "white", ([216, 218, 210], [240, 240, 232]), [168, 166, 158], 7)
    touch(d, "touch", 0.36, 5)
    touch(d, "metal", 0.26, 15)
    plaster(d, "plaster", [196, 190, 178], 8)
    cup_print(d)
    street(d)
    return d
