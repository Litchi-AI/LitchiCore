"""Procedural maps of the marker film. Colours are linear light; nothing comes from a photograph."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import fft
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from litchisim.render.finish import encoded, normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep

DESK = 1.74, 0.87  # metres covered by one tile of oak
STAVES = 8  # differently grown staves in that tile
SHEET = 0.594, 0.420  # an A2 drawing sheet
PEN = 0.191, 0.0901  # length and girth of a marker


def save(folder, name, **maps):
    """Write the maps of one finish; the keys are the arguments of ``Desk.look``."""
    folder.mkdir(parents=True, exist_ok=True)
    return {
        kind: save_map(
            folder / f"{name}_{kind}.png", encoded(x) if kind == "color" else x
        )
        for kind, x in maps.items()
    }


def cloud(shape, cells, seed, slope=1.6):
    """Tileable fractal noise in 0..1 whose largest features are 1/``cells`` of the tile (rows, columns)."""
    white = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
    y = fft.fftfreq(shape[0], 1 / shape[0])[:, None] / cells[0]
    x = fft.rfftfreq(shape[1], 1 / shape[1])[None] / cells[1]
    gain = (1 + y * y + x * x) ** (-0.5 * slope - 0.5)
    noise = fft.irfft2(
        fft.rfft2(white, workers=-1) * gain.astype(np.float32), shape, workers=-1
    )
    low, high = np.percentile(noise[::3, ::3], (1, 99))
    return np.clip((noise - low) / (high - low), 0, 1)


def step(a, b, x):
    return smoothstep((x - a) / (b - a))


def mix(a, b, w):
    w = np.asarray(w)[..., None]
    return np.asarray(a, np.float32) * (1 - w) + np.asarray(b, np.float32) * w


def scratches(shape, count, length, seed, spread=np.pi):
    """Hairline scratches, 0..1; ``length`` is the mean in pixels."""
    rng = np.random.default_rng(seed)
    image = Image.new("L", shape[::-1])
    pen = ImageDraw.Draw(image)
    for _ in range(count):
        x, y = rng.uniform(0, shape[1]), rng.uniform(0, shape[0])
        a, s = rng.uniform(-spread, spread) / 2, rng.gamma(2, length / 2)
        bend = rng.normal(0, 0.06) * s
        line = [
            (x + s * t * np.cos(a) - bend * t * t * np.sin(a),
             y + s * t * np.sin(a) + bend * t * t * np.cos(a))
            for t in np.linspace(0, 1, 7)
        ]
        pen.line(line, fill=int(rng.uniform(70, 255)), width=1)
    return np.asarray(image, np.float32) / 255


def fingerprints(shape, pixel, count, seed):
    """Greasy ridge prints, 0..1. ``pixel`` is the size of a pixel in metres."""
    rng = np.random.default_rng(seed)
    out = np.zeros(shape, np.float32)
    half = int(0.011 / pixel)
    y, x = np.mgrid[-half:half, -half:half] * pixel
    for k in range(count):
        a = rng.uniform(0, np.pi)
        u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
        warp = 0.0022 * (cloud(x.shape, (3, 3), seed + k + 1) - 0.5)
        ridges = 0.5 + 0.5 * np.sin(
            2 * np.pi * (np.hypot(u, 0.7 * v + 0.0016) + warp) / 0.00048
        )
        patch = step(1, 0.7, np.hypot(u / 0.0095, v / 0.0068) + 60 * warp) * ridges
        i, j = rng.integers(0, shape[0]), rng.integers(0, shape[1])
        rows = np.arange(i, i + 2 * half) % shape[0]
        cols = np.arange(j, j + 2 * half) % shape[1]
        out[np.ix_(rows, cols)] = np.maximum(
            out[np.ix_(rows, cols)], rng.uniform(0.4, 1) * patch
        )
    return out


def oak(folder):
    """Oiled oak staves with the grain along u."""
    shape = 4096, 8192
    pixel = DESK[0] / shape[1]
    rng = np.random.default_rng(5)
    x = (np.arange(shape[1]) + 0.5) * pixel
    wave = cloud(shape, (10, 3), 1, 2.4) - 0.5
    tone = np.empty(shape, np.float32)
    shade = np.empty((shape[0], 1), np.float32)
    height = shape[0] // STAVES
    for k in range(STAVES):
        rows = slice(k * height, (k + 1) * height)
        y = (np.arange(height)[:, None] - height / 2) * pixel
        phase = rng.uniform(0, 2 * np.pi, 2)
        drift = 0.010 * np.sin(2 * np.pi * x / DESK[0] + phase[0])
        depth = rng.uniform(0.004, 0.07) + 0.012 * np.sin(
            2 * np.pi * x / DESK[0] + phase[1]
        )
        ring = np.hypot(
            y - rng.uniform(-0.06, 0.06) - drift + 0.010 * wave[rows], depth
        ) / rng.uniform(0.0022, 0.0038)
        ring -= np.floor(ring)
        tone[rows] = ring**1.6 * (1 - step(0.84, 1, ring))
        shade[rows] = rng.uniform(-0.24, 0.24)
    fibre = cloud(shape, (900, 14), 2, 1.0)
    pores = step(0.80, 1.0, cloud(shape, (1100, 70), 3, 2.0)) * (0.35 + 0.65 * tone)
    worn = cloud(shape, (3, 5), 4)
    marks = scratches(shape, 700, 90, 5)
    grey = np.clip(0.16 + 0.52 * tone + shade + 0.30 * (fibre - 0.5) + 0.20 * worn, 0, 1)
    color = mix((0.40, 0.292, 0.190), (0.155, 0.101, 0.062), grey)
    color *= (1 - 0.50 * pores + 0.10 * marks)[..., None]
    relief = -3.0e-5 * pores - 1.2e-5 * tone - 1.5e-5 * marks + 6e-6 * fibre
    return save(
        folder,
        "oak",
        color=color,
        rough=0.36 + 0.16 * worn + 0.18 * pores - 0.05 * fibre,
        normal=normal_map(relief, pixel, wrap=True),
    )


def sheet(folder, inks):
    """A drawing sheet in use: pencil layout, marker swatches and a few test strokes.

    The top of the image is the far side of the desk as the camera sees it.
    """
    shape = 2896, 4096
    pixel = SHEET[0] / shape[1]
    rng = np.random.default_rng(17)

    def at(x, y):
        return x / pixel, y / pixel

    tooth = cloud(shape, (420, 420), 6, 1.2)
    fibre = scratches(shape, 5000, 26, 7)
    drag = cloud(shape, (260, 3), 9, 1.0)  # streaks left by the felt
    paper = np.array([0.735, 0.705, 0.640], np.float32)
    color = paper * (0.965 + 0.05 * tooth - 0.035 * fibre)[..., None]

    def stroke(x, y, length, width, ink, density, angle=0.0):
        """One pass of a chisel tip: wet edges, a dry end and streaks along the way."""
        c, s = np.cos(angle), np.sin(angle)
        ends = np.array([(0, 0), (length, 0), (length + 0.0015, width), (0.001, width)])
        ends = ends @ [[c, s], [-s, c]] + [x, y]
        left, top = (int(p / pixel) - 40 for p in ends.min(axis=0))
        right, low = (int(p / pixel) + 40 for p in ends.max(axis=0))
        mask = Image.new("L", (right - left, low - top))
        ImageDraw.Draw(mask).polygon([tuple(p / pixel - (left, top)) for p in ends], fill=255)
        body = gaussian_filter(np.asarray(mask, np.float32) / 255, 1.6)
        rim = np.clip(body - gaussian_filter(body, 7), 0, 1)
        box = slice(top, low), slice(left, right)
        wet = body * (0.80 + 0.30 * drag[box]) * (0.88 + 0.16 * tooth[box]) + 0.35 * rim
        color[box] *= np.exp(density * wet[..., None] * np.log(np.maximum(ink, 0.02)))

    # Swatch ladder: every ink in one, two and three layers.
    for k, ink in enumerate(inks):
        for layer in range(3):
            stroke(0.066 + 0.031 * k, 0.330 + 0.0165 * layer, 0.026, 0.0135,
                   ink, 0.55 + 0.30 * layer, rng.normal(0, 0.012))
    for k in range(5):
        stroke(0.385, 0.318 + 0.0098 * k, rng.uniform(0.085, 0.125), 0.0092,
               inks[k % 2], 0.75, rng.normal(0, 0.015))

    pencil = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(pencil)

    # An armchair rendered in greys, clear of the place where the markers lie: boxes in perspective,
    # each face laid in with parallel strokes.
    def project(p):
        view = Rotation.from_euler("zx", (-34, -62), degrees=True)
        x, y, z = view.apply(np.subtract(p, (0.5, 0.45, 0.40))).T
        return np.c_[x, -y] * (0.29 / (3.4 - z))[:, None] + (0.196, 0.254)

    chair = (((0.02, 0.72, 0.08), (0.98, 0.95, 0.95)), ((0.02, 0.0, 0.08), (0.20, 0.72, 0.60)),
             ((0.20, 0.02, 0.10), (0.80, 0.72, 0.42)), ((0.80, 0.0, 0.08), (0.98, 0.72, 0.60)))
    for k, (low_, high_) in enumerate(chair):
        for axis, end, ink, density in ((2, high_, 5, 0.22), (0, high_, 5, 0.95), (1, low_, 5, 0.50)):
            a, b = (i for i in range(3) if i != axis)
            face = np.tile(np.asarray(end, float), (4, 1))
            face[:, a] = np.take((low_[a], high_[a]), (0, 1, 1, 0))
            face[:, b] = np.take((low_[b], high_[b]), (0, 0, 1, 1))
            corner = [tuple(q) for q in project(face) / pixel]
            draw.polygon(corner, fill=0)
            mask = Image.new("L", shape[::-1])
            ImageDraw.Draw(mask).polygon(corner, fill=255)
            body = gaussian_filter(np.asarray(mask, np.float32) / 255, 1.6)
            laps = 0.5 + 0.5 * np.sign(np.sin(np.arange(shape[0]) * pixel * 2 * np.pi / 0.0092 + k + axis))
            wet = density * (0.84 + 0.26 * drag + 0.10 * gaussian_filter(laps, 1.5)[:, None])
            wash = paper * np.exp(wet[..., None] * np.log(np.maximum(inks[ink], 0.02)))
            color = mix(color, wash, body)
            for p, q in zip(corner, corner[1:] + corner[:1]):
                over = 0.04 * np.subtract(q, p)
                draw.line([tuple(np.subtract(p, over)), tuple(np.add(q, over))], fill=205, width=4)

    # Pencil: a border, swatch boxes and a stool.

    def line(*points, weight=150, width=3):
        for a, b in zip(points[:-1], points[1:]):
            over = 0.03 * np.subtract(b, a)
            draw.line([at(*np.subtract(a, over)), at(*np.add(b, over))],
                      fill=weight, width=width)

    line((0.03, 0.03), (0.564, 0.03), (0.564, 0.39), (0.03, 0.39), (0.03, 0.03), weight=90)
    line((0.03, 0.312), (0.564, 0.312), weight=80, width=2)
    for x in (0.052,):
        line((x, 0.205), (x + 0.062, 0.205), (x + 0.056, 0.215), (x + 0.006, 0.215), (x, 0.205))
        for foot, top in ((-0.006, 0.008), (0.022, 0.024), (0.066, 0.054)):
            line((x + top, 0.215), (x + foot, 0.297), weight=130)
        line((x, 0.268), (x + 0.06, 0.270), weight=110)
    font = ImageFont.load_default(size=78)
    for k, name in enumerate(("23", "81", "14", "65", "47", "02")):
        draw.text(at(0.0725 + 0.031 * k, 0.3165), name, fill=135, font=font)
    lead = np.asarray(pencil, np.float32) / 255 * (0.45 + 0.75 * tooth)
    smudge = 0.05 * step(0.6, 1, cloud(shape, (3, 4), 8))
    color = mix(color * (1 - smudge)[..., None], (0.09, 0.09, 0.095), np.clip(lead, 0, 0.9))
    relief = 1.4e-5 * tooth + 1.6e-5 * fibre - 1e-5 * lead
    return save(folder, "sheet", color=color, normal=normal_map(relief, pixel))


def pen_maps(folder, name, tint, body, letters, code, label, roll, seed):
    """One turn of a marker. u runs from the cap end to the tail, v counter-clockwise around it.

    ``roll`` turns the print from the top of the marker towards the camera, in degrees.
    """
    from .scene import TIP

    shape = 1932, 4096
    pixel = PEN[0] / shape[1]
    x = TIP - (np.arange(shape[1]) + 0.5) * pixel
    cap = (x > 0.1070) | (x < -0.0222)
    wide = np.broadcast_to(cap, shape)
    color = np.where(wide[..., None], np.float32(tint), np.float32(body))
    flow = cloud(shape, (5, 9), seed)
    color = color * (0.965 + 0.07 * flow)[..., None]

    ink = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(ink)
    middle = (0.75 + roll / 360) * shape[0]  # v runs up while rows run down, the top is at v = 1/4

    def text(at_x, dy, words, size, **style):
        font = ImageFont.load_default(size=size / pixel)
        draw.text(((TIP - at_x) / pixel, middle + dy / pixel), words, fill=255,
                  font=font, anchor="lm", **style)

    def bar(x0, x1, dy, h):
        draw.rectangle([(TIP - x1) / pixel, middle + (dy - h / 2) / pixel,
                        (TIP - x0) / pixel, middle + (dy + h / 2) / pixel], fill=255)

    text(0.0925, 0, code, 0.0074, stroke_width=3)
    text(0.0800, -0.0014, label, 0.0032)
    text(0.0800, 0.0024, "twin tip  alcohol based", 0.0021)
    bar(0.0815, 0.08175, 0, 0.0072)
    bar(-0.0150, 0.0560, 0.0048, 0.00022)
    text(0.0100, 0.0010, "fine", 0.0030)
    rng = np.random.default_rng(seed)
    left = 0.0360
    while left > 0.0170:  # a batch code on the grip side
        w = rng.choice([0.00022, 0.00022, 0.00044, 0.00066])
        bar(left - w, left, -0.0002, 0.0044)
        left -= w + rng.choice([0.00026, 0.00052])
    rub = step(0.90, 0.72, cloud(shape, (26, 40), seed + 1, 1.0))
    ink = gaussian_filter(np.asarray(ink, np.float32) / 255, 0.6) * (0.62 + 0.38 * rub)
    ink *= ~wide
    color = mix(color, letters, 0.93 * ink)

    ring = np.exp(-(((x - 0.1070) / 0.00045) ** 4))  # white collar under the cap
    color = mix(color, (0.80, 0.80, 0.735), np.broadcast_to(ring, shape))
    gap = np.maximum(np.exp(-(((x - 0.1057) / 0.0006) ** 4)),
                     np.exp(-(((x + 0.0220) / 0.0008) ** 4)))
    color = mix(color, (0.012, 0.014, 0.022), np.broadcast_to(0.95 * gap, shape))

    scuffs = scratches(shape, 420, 120, seed + 2)
    touch = fingerprints(shape, pixel, 26, seed + 3)
    grime = cloud(shape, (6, 14), seed + 4)
    color *= (0.97 + 0.05 * grime + 0.16 * scuffs)[..., None]
    rough = np.where(cap, 0.19, 0.25) + 0.13 * grime + 0.20 * touch + 0.18 * scuffs + 0.10 * ink
    v = (np.arange(shape[0]) + 0.5)[:, None] / shape[0]
    seam = sum(np.exp(-(((v - side) * PEN[1] / 0.00016) ** 2)) for side in (0.39 - roll / 360, 0.89 - roll / 360))
    sink = cloud(shape, (3, 7), seed + 5, 3.0)
    relief = 1.6e-5 * seam + 1.4e-5 * sink + 7e-6 * ink - 4e-6 * scuffs
    return save(folder, name, color=np.clip(color, 0, 1), rough=rough,
                normal=normal_map(relief, pixel))


def band_maps(folder):
    """Dipped rubber cord: fine draw lines along u, a moulding line and pale bloom."""
    shape = 512, 8192
    lines = cloud(shape, (60, 26), 41, 1.0)
    bloom = cloud(shape, (5, 70), 42, 0.9)
    pits = step(0.86, 1, cloud(shape, (60, 700), 43, 1.6))
    v = (np.arange(shape[0]) + 0.5)[:, None] / shape[0]
    seam = np.exp(-(((v - 0.30) / 0.012) ** 2))
    rubbed = scratches(shape, 900, 60, 44, 0.9)
    color = mix((0.60, 0.024, 0.014), (0.66, 0.185, 0.145), 0.62 * step(0.35, 1, bloom))
    color *= (0.84 + 0.24 * lines - 0.30 * pits - 0.16 * seam + 0.16 * rubbed)[..., None]
    relief = 2.2e-5 * lines - 3.2e-5 * pits + 5.0e-5 * seam
    return save(folder, "band", color=color, rough=0.38 + 0.30 * bloom + 0.12 * pits,
                normal=normal_map(relief, 2.4e-5, wrap=True))


def shells(folder):
    """Handled robot covers (0.3 m tile), moulded hand shells, turned alloy and fingertip rubber (0.05 m tiles)."""
    shape = 2048, 2048
    smear, wipe = cloud(shape, (5, 5), 51), cloud(shape, (60, 7), 52, 1.2)
    marks, nicks = scratches(shape, 420, 60, 53), scratches(shape, 150, 190, 58)
    peel = cloud(shape, (130, 130), 54, 2.5)
    cover = save(
        folder, "cover",
        color=np.float32([0.62, 0.62, 0.60]) * (0.90 + 0.10 * smear + 0.03 * wipe - 0.14 * marks)[..., None],
        rough=0.25 + 0.18 * smear + 0.10 * wipe + 0.10 * marks,
        normal=normal_map(1.6e-5 * peel - 8e-6 * marks, 0.3 / 2048, wrap=True))
    grit = cloud(shape, (520, 520), 55, 1.2)
    touch = fingerprints(shape, 0.05 / 2048, 7, 56)
    hand = save(
        folder, "hand",
        color=np.float32([0.58, 0.58, 0.565]) * (0.91 + 0.09 * smear - 0.16 * nicks)[..., None],
        rough=0.27 + 0.17 * smear + 0.12 * touch + 0.14 * nicks,
        normal=normal_map(2.6e-6 * grit + 1.4e-5 * smear, 0.05 / 2048, wrap=True))
    turned = cloud(shape, (900, 6), 57, 0.8)  # fine lines left by the tool
    alloy = save(
        folder, "alloy",
        color=np.float32([0.60, 0.61, 0.62]) * (0.94 + 0.06 * smear - 0.10 * marks)[..., None],
        rough=0.27 + 0.10 * smear + 0.10 * touch + 0.08 * turned,
        normal=normal_map(1.3e-6 * grit + 1.1e-6 * turned, 0.05 / 2048, wrap=True))
    pad = save(
        folder, "pad",
        color=np.float32([0.030, 0.032, 0.036]) * (0.85 + 0.45 * smear)[..., None],
        rough=0.50 + 0.18 * smear + 0.06 * touch,
        normal=normal_map(5e-6 * grit, 0.05 / 2048, wrap=True))
    return cover, hand, alloy, pad


def wall(folder):
    """Rolled emulsion paint, 0.8 m tile."""
    shape = 2048, 2048
    stipple = cloud(shape, (190, 190), 61, 2.6)
    tone = cloud(shape, (2, 3), 62, 2.0)
    return save(folder, "wall",
                color=np.float32([0.205, 0.245, 0.235]) * (0.93 + 0.12 * tone)[..., None],
                normal=normal_map(1.7e-4 * stipple, 0.8 / 2048, wrap=True))


def pages(folder):
    """The cut edge of a book block; leaves stack along v, one tile is 40 mm."""
    leaf = cloud((512, 512), (170, 1), 71, 0.7)
    return save(folder, "pages", color=np.float32([0.66, 0.61, 0.50]) * (0.62 + 0.42 * leaf)[..., None])
