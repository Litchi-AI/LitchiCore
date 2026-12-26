"""Draw the trash-bag shot's procedural maps into ``textures/`` beside this file.

    python data/runtime/trash_bag/set/build_textures.py

The film's map covers the flat bag (u = film arc s over both faces, v = film height h). Height fields are in metres, so
the normal maps carry real slopes. Everything is drawn from fixed seeds; no photograph is used.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from litchisim.render.finish import encoded, normal_map, save_map

OUT = Path(__file__).resolve().parent / "textures"
FACE_W, FILM_H, SEAL_H = 0.549, 0.584, 0.5602   # one face's width, the bag's height, the hem's heat seal [m]


def noise(rng, shape, sigma):
    """Smooth periodic noise of unit variance."""
    z = gaussian_filter(rng.standard_normal(shape), sigma, mode="wrap")
    return z / z.std()


def facets(rng, spacing, size, shape):
    """Flat facets between random points, periodic in x: the creased plates of a crumpled sheet (unit variance)."""
    lx, ly = size
    n = int(lx * (ly + 4 * spacing) / spacing ** 2)
    p = rng.random((n, 2)) * [lx, ly + 4 * spacing] - [0, 2 * spacing]
    z = rng.standard_normal(n)
    p = np.concatenate([p + [k * lx, 0] for k in (-1, 0, 1)])
    x, y = np.meshgrid((np.arange(shape[1]) + 0.5) * lx / shape[1], (np.arange(shape[0]) + 0.5) * ly / shape[0])
    return LinearNDInterpolator(p, np.tile(z, 3), fill_value=0.0)(x, y)


def creases(field, dx, width):
    """Thin lines along the zero contours of a faceted field."""
    gy, gx = np.gradient(field, dx)
    return np.exp(-(field / (np.hypot(gx, gy) * width + 1e-9)) ** 2)


def film():
    rng = np.random.default_rng(12)
    shape = ny, nx = 2176, 4096
    size = lx, ly = 2 * FACE_W, FILM_H
    dx = lx / nx
    s = (np.arange(nx) + 0.5) * dx
    h = (ly - (np.arange(ny) + 0.5) * ly / ny)[:, None]                  # the first row is the bag's top
    worked = np.clip(0.55 + 0.28 * noise(rng, shape, 170), 0.15, 1.0)    # some areas crumpled, some smooth
    z = 1.9 * worked * (1.15e-3 * facets(rng, 0.030, size, shape) + 0.78e-3 * facets(rng, 0.010, size, shape))
    z += worked ** 2 * 0.40e-3 * facets(rng, 0.0042, size, shape)
    for spacing, gain in ((0.045, 0.32e-3), (0.022, 0.20e-3)):
        z += worked * gain * creases(facets(rng, spacing, size, shape), dx, 0.00045)
    # the bag leaves its box folded: alternating sharp folds down each face and across it
    for k in range(8):
        d = (s - k * FACE_W / 4 + FACE_W) % FACE_W
        d = np.minimum(d, FACE_W - d) if k % 4 == 0 else np.abs(s - k * FACE_W / 4)
        z += (-1) ** k * 0.32e-3 * np.exp(-d / 0.0016)
    for k, at in enumerate((0.142, 0.286, 0.431)):
        z += (-1) ** k * 0.30e-3 * np.exp(-np.abs(h - at) / 0.0016)
    # the heat seal shrinks the hem: short vertical puckers run off it on both sides
    pucker = np.zeros(nx)
    for k in rng.integers(110, 330, 46):
        pucker += rng.normal() * np.cos(2 * np.pi * (k * s / lx + rng.random()))
    pucker /= pucker.std()
    reach = np.where(h < SEAL_H, np.exp(-np.clip(SEAL_H - h, 0, None) / 0.055), 0.55)
    z += 0.22e-3 * pucker * reach * (0.75 + 0.25 * noise(rng, shape, (60, 12)))
    z = gaussian_filter(z, 1.1, mode=("nearest", "wrap"))
    # seals: a knurled band at the hem, plain welded bands at the sides and the bottom
    seal = np.exp(-((h - SEAL_H) / 0.0013) ** 4)
    side = np.minimum(s % FACE_W, FACE_W - s % FACE_W)
    weld = np.maximum(np.exp(-((side - 0.004) / 0.0011) ** 4), np.exp(-((h - 0.004) / 0.0011) ** 4))
    knurl = np.cos(2 * np.pi * s / 0.0016) * np.cos(2 * np.pi * h / 0.0013)
    save_map(OUT / "film_normal.png", normal_map(z * (1 - 0.8 * seal) + seal * 0.05e-3 * knurl - weld * 0.06e-3, dx))


def tape():
    """The drawstring tape: u along it, v across its width; lengthwise folds and short cross crinkles."""
    rng = np.random.default_rng(5)
    nx, ny, lx, ly = 2048, 256, 0.24, 0.030
    v = np.arange(ny)[:, None] / ny
    z = np.zeros((ny, nx))
    for _ in range(7):
        line = rng.random() + 0.06 * gaussian_filter1d(rng.standard_normal(nx), 130, mode="wrap") * 16
        d = np.abs((v - line + 0.5) % 1 - 0.5) * ly
        z += rng.choice([-1, 1]) * 0.20e-3 * np.exp(-d / 0.0007)
    z += 0.16e-3 * facets(rng, 0.0055, (lx, ly), (ny, nx))
    save_map(OUT / "tape_normal.png", normal_map(gaussian_filter(z, 0.8, mode="wrap"), lx / nx))


def smudges(rng, shape, prints, pixel):
    """Wiping streaks, cloudy grease and a few fingerprints (0 clean .. 1 greasy)."""
    out = 0.16 * noise(rng, shape, 60) + 0.10 * noise(rng, shape, (4, 70)) + 0.05 * noise(rng, shape, 3)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for _ in range(prints):
        cy, cx, a = rng.random() * shape[0], rng.random() * shape[1], rng.random() * np.pi
        dy = (yy - cy + shape[0] / 2) % shape[0] - shape[0] / 2
        dx = (xx - cx + shape[1] / 2) % shape[1] - shape[1] / 2
        p, q = (dx * np.cos(a) + dy * np.sin(a)) * pixel, (-dx * np.sin(a) + dy * np.cos(a)) * pixel
        body = np.exp(-((p / 0.0085) ** 2 + (q / 0.0065) ** 2) ** 2)
        ridges = 0.6 + 0.4 * np.cos(2 * np.pi * np.hypot(p * 0.8, q + 0.004) / 0.00055)
        out += rng.uniform(0.5, 1.0) * body * ridges
    return out


def scratches(rng, shape, count):
    """Fine hairline marks, mostly short (0 .. 1)."""
    image = Image.new("L", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(image)
    for _ in range(count):
        x, y = rng.random() * shape[1], rng.random() * shape[0]
        length, angle = rng.gamma(1.5, 28), rng.normal(0.25, 0.5) + rng.choice([0, 1.5])
        bend = rng.normal(0, 0.25)
        t = np.linspace(0, 1, 12)
        path = np.c_[x + length * t * np.cos(angle + bend * t), y + length * t * np.sin(angle + bend * t)]
        draw.line([tuple(p) for p in path], fill=int(rng.uniform(40, 255)), width=1)
    return gaussian_filter(np.asarray(image) / 255.0, 0.55) * 1.6


def finishes():
    """The cabinets' paint, the robots' handled white shells and the bin's powder coat."""
    rng = np.random.default_rng(31)
    shape = (1024, 1024)
    paint = noise(rng, shape, 2.2) * 5e-6 + noise(rng, shape, 5.5) * 12e-6                          # roller stipple
    save_map(OUT / "paint_normal.png", normal_map(paint, 0.30 / 1024))
    save_map(OUT / "paint_rough.png", np.clip(0.40 + 0.09 * smudges(rng, shape, 5, 0.9 / 1024), 0.2, 0.75))
    handled = np.clip(smudges(rng, shape, 9, 0.32 / 1024), 0, 2)
    tone = 0.50 + 0.012 * noise(rng, shape, 90) - 0.020 * handled - 0.05 * scratches(rng, shape, 26)
    save_map(OUT / "shell_tone.png", encoded(tone)[..., None] * [1.0, 0.998, 0.985])

    shape = (1024, 2048)                                                                            # 0.91 x 0.45 m
    peel = noise(rng, shape, 0.9) * 6e-6 + noise(rng, shape, 2.2) * 8e-6
    scratch = scratches(rng, shape, 150)
    save_map(OUT / "bin_normal.png", normal_map(peel - 12e-6 * scratch, 0.45 / 1024))
    smudges(rng, shape, 22, 0.45 / 1024)                        # unused; keeps the random sequence behind bin_tone.png
    height = 1 - (np.arange(shape[0])[:, None] + 0.5) / shape[0]
    scuffs = np.clip(noise(rng, shape, (2.0, 22)) - 1.1, 0, 1) * np.exp(-height / 0.10)             # shoes and the mop
    dust = np.clip(0.5 + 0.35 * noise(rng, shape, 50), 0, 1) * (0.25 + 0.75 * np.exp(-height / 0.25))
    tone = 0.040 + 0.006 * noise(rng, shape, 0.8) + 0.035 * scratch + 0.10 * scuffs + 0.020 * dust
    save_map(OUT / "bin_tone.png", encoded(np.maximum(tone, 0.01))[..., None] * [1.0, 1.0, 1.01])


def bag_box():
    """The bags' own box: plain white board, a teal band, a drawing of a tied bag and generic lettering."""
    n, white, line = 768, (247, 248, 246), (60, 70, 72)
    squash = 118 / 250                                          # the box is 250 x 118 mm, so shapes are drawn narrow
    band = int(0.62 * n)
    image = Image.new("RGB", (n, n), (226, 228, 224))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, band, n, n], fill=(28, 104, 112))
    draw.rectangle([0, int(0.585 * n), n, int(0.605 * n)], fill=(196, 44, 40))

    def at(x, y):
        return 0.24 * n + x * 0.27 * n * squash, 0.50 * n + y * 0.27 * n

    draw.ellipse([at(-1, -0.55), at(1, 1.15)], fill=white, outline=line, width=4)
    draw.polygon([at(-0.20, -0.45), at(0.20, -0.45), at(0.36, -0.92), at(-0.36, -0.92)], fill=white, outline=line)
    draw.line([at(-0.75, -0.85), at(0, -0.50), at(0.75, -0.85)], fill=(200, 40, 38), width=9)
    text = Image.new("L", (round(n / squash), n))               # drawn in proportion, then squashed like the rest
    pen = ImageDraw.Draw(text)
    for x, y, size, words in ((720, 100, 104, "KITCHEN BAGS"), (724, 246, 58, "with drawstring"),
                              (724, 560, 66, "40 bags     50 litres")):
        pen.text((x, y), words, fill=255, font=ImageFont.load_default(size), stroke_width=2 if size > 60 else 1)
    text = text.resize((n, n), Image.LANCZOS)
    image.paste((44, 60, 66), mask=text)
    on_band = text.copy()
    on_band.paste(0, (0, 0, n, band))
    image.paste((236, 238, 234), mask=on_band)

    rng = np.random.default_rng(21)
    print_ = np.asarray(image) / 255.0 * (1 + 0.012 * noise(rng, (n, n), 1.2))[..., None]
    y, x = np.mgrid[:n, :n] / n
    edge = np.minimum.reduce([x, 1 - x, y, 1 - y])
    wear = 0.6 * (np.clip(1 - edge / 0.010, 0, 1) * (noise(rng, (n, n), 4) > 0.2))[..., None]
    save_map(OUT / "box_albedo.png", print_ * (1 - wear) + wear * [0.72, 0.66, 0.56])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    film()
    tape()
    finishes()
    bag_box()
