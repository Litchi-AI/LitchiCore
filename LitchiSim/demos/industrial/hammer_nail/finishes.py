"""Bake small-scale wear once, in object space, next to the presentation layer."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
from scipy.ndimage import gaussian_filter


def _noise(rng, shape, grid):
    rnd = rng.standard_normal(grid, dtype=np.float32)
    return np.asarray(Image.fromarray(rnd).resize(shape[::-1], Image.Resampling.BICUBIC))


def _scratches(rng, shape, count, length, slope):
    marks = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(marks)
    for _ in range(count):
        y, x = rng.random(2) * shape
        dx = rng.exponential(length)
        dy = dx * rng.normal(0, slope)
        draw.line((x, y, x+dx, y+dy), int(rng.integers(45, 255)), width=int(rng.choice([1, 1, 2])))
    return gaussian_filter(np.asarray(marks, np.float32) / 255, .6)


def _maps(folder, name, rgb, rough, height):
    """A unit tangent normal from the local height gradient, with OpenGL green."""
    dy, dx = np.gradient(height)
    normal = np.stack((-dx, dy, np.ones_like(dx)), -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    channels = (("color", rgb), ("rough", rough * 255), ("normal", 127.5 * (normal + 1)))
    result = []
    for suffix, pixels in channels:
        path = folder / f"{name}_{suffix}.png"
        Image.fromarray(np.clip(pixels+.5, 0, 255).astype(np.uint8)).save(path, compress_level=2)
        result.append(path)
    return result


def forging(folder):
    """A 200 x 100 mm projection. Reserve the last 40 mm for the striking face."""
    rng = np.random.default_rng(628)
    size = (1024, 2048)
    y, u = np.ogrid[:size[0], :size[1]]
    x = (u.astype(np.float32) + .5) * (200 / size[1]) - 78
    y = (y.astype(np.float32) + .5) * (100 / size[0]) - 50
    clouds = _noise(rng, size, (15, 34))
    tooth = _noise(rng, size, (308, 109))
    pits = _noise(rng, size, (230, 458))
    scale = np.clip((pits + clouds * .46 - 1.1) * 1.55, 0, 1)
    band = np.clip((np.abs(x + 1) - 13 + .78*tooth) * .118, 0, 1)
    poll = np.clip((-x - 55.5 + .22*pits) * 2, 0, 1)
    claw = np.clip((x - 63) / 14, 0, 1)
    spun = np.sin(25*x + .2*pits)
    radius = np.hypot(x - 102, y)
    grind = np.where(x > 82, np.cos(19 * radius), np.where(poll > .5, spun, tooth))
    scratches = _scratches(rng, size, 2750, 29, .22) + _scratches(rng, size, 800, 18, 1.6)
    wear = np.clip(.49 * (1 - band) + .86 * poll + .56 * claw + scratches, 0, 1)
    speckle = rng.standard_normal(size, dtype=np.float32)
    light = 95 + 99*wear + 8*clouds + 9*grind + 9*speckle - 30*scale
    rough = .42 - .20*wear + .042*clouds + .037*grind + .09*scale
    relief = .055*tooth + .024*speckle - .124*scratches - .078*scale + .027*grind
    return _maps(folder, "steel", light[..., None] * (.86, .945, 1.04), rough, relief)


def bench(folder, varnish):
    rng = np.random.default_rng(517)
    img = Image.open(varnish)
    img = ImageEnhance.Color(img).enhance(.55)
    size = (3072, 3584)
    pixels = np.asarray(img.resize(size[::-1], Image.Resampling.LANCZOS), np.float32)
    base = np.empty_like(pixels)
    seam = np.zeros(size, np.float32)
    # Long, individually finished lamellae, 70 to 105 mm across.
    start = 0
    while start < size[0]:
        end = min(size[0], start + int(rng.uniform(205, 310)))
        row = pixels[start:end]
        base[start:end] = np.roll(row, int(rng.integers(0, size[1])), axis=1) * rng.uniform(.79, 1.05)
        seam[start:start+2] = .95
        start = end
    seam = gaussian_filter(seam, .65)
    stain = _noise(rng, size, (16, 21))
    gouge = _scratches(rng, size, 3300, 114, .35) + _scratches(rng, size, 1600, 52, 2.)
    flecks = rng.standard_normal(size, dtype=np.float32)
    value = 1.01 - .7*seam + .065*stain + .43*gouge + .029*flecks
    height = .34 * base[..., 0] / 255 - .53*seam - .4*gouge + .027*flecks
    return _maps(folder, "oak", base * value[..., None], .47 + .045*stain + .15*gouge, height)


def pine(folder, timber):
    """Planed face with latewood bands following the board, and fine torn fibres."""
    rng = np.random.default_rng(986)
    size = (2720, 4096)
    img = Image.open(timber)
    base = np.asarray(img.crop((88, 297, 1936, 1518)).resize(size[::-1], Image.Resampling.LANCZOS),
                      np.float32)
    y, x = np.ogrid[:size[0], :size[1]]
    y = (y.astype(np.float32) / size[0] - .5) * 240
    x = (x.astype(np.float32) / size[1] - .5) * 360
    phase = (y + .015*x + 1.8*np.sin(.028*x + .045*y) + 3*np.cos(y*.083)
             + .46*_noise(rng, size, (13, 5)))
    ring = np.clip(1.3 * np.sin(phase*1.65) - .48, 0, 1)**2
    fibre = _noise(rng, size, (1800, 52))
    cut = _scratches(rng, size, 3000, 56, .033)
    speckle = rng.standard_normal(size, dtype=np.float32)
    level = 1.05 - .14*ring + .034*fibre + .17*cut + .023*speckle
    color = ((base - 125)*1.45 + 135)*level[..., None] * np.array([1.07, 1., .88], np.float32)
    # Two short interrupted graphite layout strokes at the pilot hole.
    guide = np.maximum(0, 1 - np.minimum(abs(x+60+.018*y), abs(y-.021*(x+60))) / .26)
    guide *= np.clip((12 - np.hypot(x+60, y)) / 5, 0, 1) * np.clip(.56+.22*speckle, 0, 1)
    color *= (1 - .60*guide)[..., None]
    height = .054*fibre + .02*speckle - .11*ring - .34*cut
    return _maps(folder, "pine", color, .56+.055*fibre-.07*ring, height)


def end_grain(folder):
    rng = np.random.default_rng(710)
    size = (512, 2048)
    z, x = np.ogrid[:size[0], :size[1]]
    x = (x.astype(np.float32) / size[1] - .43) * 240
    depth = 136 - z.astype(np.float32) * 58 / size[0]
    grain = np.hypot(x, depth) + 1.5*np.sin(x*.092) + .31*_noise(rng, size, (8, 13))
    dark = np.maximum(np.sin(grain*1.55), 0)**5
    saw = _noise(rng, size, (21, 1310))
    pores = rng.standard_normal(size, dtype=np.float32)
    level = .91 - .17*dark + .026*saw + .031*pores + .043*_noise(rng, size, (5, 29))
    return _maps(folder, "end", level[..., None] * (173, 138, 94), .67+.05*dark, .05*pores+.05*saw)


def patina(folder):
    """Powder coating rubbed through at the exposed edges of the tool rests."""
    rng = np.random.default_rng(2205)
    size = (1024, 1024)
    v, u = np.mgrid[:1024, :1024].astype(np.float32)
    edge = np.minimum(np.minimum(u, 1023-u), np.minimum(v, 1023-v))
    coat = _noise(rng, size, (31, 32))
    dust = rng.standard_normal(size, dtype=np.float32)
    wear = _scratches(rng, size, 920, 31, .57)
    wear += np.clip(1 - edge/8 + .245*coat + .27*_noise(rng, size, (184, 197)), 0, 1) * (edge < 22)
    chips = np.clip((wear - .49)*2.5, 0, 1)
    paint = (1 + .031*coat + .026*dust)[..., None] * (35, 76, 78) + wear[..., None]*28
    color = paint + chips[..., None]*(64, 43, 32)
    relief = .024*dust - .081*wear - .19*chips
    # Partial, oily finger arcs chiefly break up the specular highlight.
    offset = np.hypot((u-573)*.72, v-475)
    ridges = np.cos(offset*1.64 + .42*coat)
    print_mask = np.exp(-((u-612)**2 + (v-505)**2) / 15200) * (.55+.33*ridges)
    return _maps(folder, "enamel", color, .38+.032*coat+.065*wear-.113*print_mask, relief)
