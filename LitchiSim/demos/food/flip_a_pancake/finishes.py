"""Deterministic breakfast textures, sampled in each object's own coordinates."""

import numpy as np
from PIL import Image, ImageDraw


def _noise(rng, size, pitch):
    h, w = size
    coarse = rng.standard_normal((max(2, round(h / pitch)), max(2, round(w / pitch))), dtype=np.float32)
    if pitch == 1:
        return coarse
    return np.asarray(Image.fromarray(coarse).resize((w, h), Image.Resampling.BICUBIC))


def _mix(a, b, amount):
    t = np.clip(amount, 0, 1)[..., None]
    return (1 - t) * np.asarray(a, np.float32) + t * np.asarray(b, np.float32)


def _normal(height):
    dy, dx = np.gradient(height)
    v = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    return 127.5 + v * (127.5 / np.sqrt(1 + dx * dx + dy * dy))[..., None]


def cake(index, brown):
    """Set batter bubbles on top, a mottled contact print underneath."""
    rng = np.random.default_rng(472 + 7 * index + brown)
    size = 1024
    axis = np.linspace(-1.02, 1.02, size, dtype=np.float32)
    r = np.hypot(axis, axis[:, None])
    large, medium, crumb, flour = [_noise(rng, r.shape, p) for p in (87, 20, 4, 1)]
    edge = r + .035 * large + .022 * medium + .013 * crumb + .008 * flour
    # A set edge has very little of the griddle's contact print.
    crust = np.clip((.90 - edge) * 17, 0, 1)
    toast = np.clip(.48 + .22 * large + .15 * medium + .075 * crumb + .06 * index, 0, 1)
    if brown:
        color = _mix((232, 152, 60), (129, 52, 14), toast)
        sear = np.exp(-((edge - .79) / .071) ** 2)
        color = _mix(color, (123, 46, 9), sear * np.clip(.43 + .28 * large, 0, 1))
        lace = medium + .43 * crumb + .11 * flour + .39 * large
        color = _mix(color, (249, 202, 124), (lace - 1.12) * 1.9)
    else:
        color = _mix((246, 226, 170), (224, 183, 113), toast)
    rim = _mix((250, 217, 149), (200, 121, 50), .37 + .14 * medium + .1 * crumb)
    color = _mix(rim, color, crust)
    # Raised collars and burst pits span ~0.3 to 4 mm on a 134 mm cake.
    bubbles = np.zeros_like(r)
    collar = np.zeros_like(r)
    for _ in range(860 if brown else 245):
        x, y = rng.integers(28, size - 28, 2)
        radius = min(rng.exponential(2.1 if brown else 5.8) + 1.2, 17.)
        d = int(radius * 1.6)
        region = np.s_[y-d:y+d+1, x-d:x+d+1]
        a = np.arange(-d, d+1, dtype=np.float32) / radius
        distance = np.hypot(a, a[:, None] * rng.uniform(.8, 1.25))
        distance += .07 * crumb[region] + .05 * flour[region]
        collar[region] += np.exp(-((distance - 1.) * 4) ** 2)
        bubbles[region] += np.clip((1.06 - distance) * 3, 0, 1)
    pits = np.clip(bubbles + np.maximum(crumb + .55 * flour - 1.48, 0) * .8, 0, 1)
    color += (4 * flour + 6 * crumb - 62 * pits + 18 * collar)[..., None]
    relief = 1.3 * medium + .39 * crumb + .10 * flour - 2.45 * pits + .55 * collar
    rough = (.63 if brown else .48) + .05 * medium + .08 * pits
    return color, rough, _normal(relief)


def iron():
    """Seasoning, local oil sheen and scrape marks on the long hot plate."""
    rng = np.random.default_rng(140)
    shape = (4096, 2752)
    oil, patches, grain, grit = [_noise(rng, shape, p) for p in (179, 31, 4, 1)]
    scuffs = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(scuffs)
    for _ in range(230):
        x, y = rng.integers([10, 10], shape[::-1])
        length = rng.integers(26, 530)
        slope = rng.uniform(-.37, .44)
        for _ in range(rng.integers(1, 6)):
            y += rng.integers(2, 17)
            draw.line((x, y, x + length, y + slope * length), int(rng.integers(23, 138)), 1)
    wear = np.asarray(scuffs) / np.float32(255)
    coat = np.clip(.5 + .27 * oil + .19 * patches + .14 * grain, 0, 1)
    value = 73 - 12 * coat + 6 * grain + 10 * grit + 90 * wear
    color = np.stack((value * .98, value, value * 1.02), axis=-1)
    rough = .492 - .175 * coat + .044 * grain + .05 * grit - .24 * wear
    return color, rough, _normal(.06 * grit + .13 * grain - .28 * wear)


def tile():
    """Hand-glazed 95 mm squares, with narrow inset grout beds."""
    rng = np.random.default_rng(739)
    size = 1536
    y, x = np.indices((size, size), dtype=np.float32)
    broad, ripple, grain = [_noise(rng, x.shape, p) for p in (55, 8, 1)]
    d = np.minimum(abs((x + 96) % 192 - 96), abs((y + 96) % 192 - 96)) + .6 * ripple
    field = rng.normal(0, 5, (8, 8)).astype(np.float32)[y.astype(int) // 192, x.astype(int) // 192]
    glaze = _mix((155, 168, 160), (199, 206, 185), .5 + .02 * field + .04 * broad)
    grout = np.clip((3.3 - d) * 1.8, 0, 1)
    color = _mix(glaze, (122, 131, 121), grout) + (1.7 * ripple + 1.1 * grain)[..., None]
    height = 1.03 * broad + .08 * ripple - np.maximum(10 - d, 0) ** 2 * .051
    return color, .21 + .50 * grout + .025 * ripple, _normal(height)


def linen():
    rng = np.random.default_rng(31)
    y, x = np.indices((1024, 1024), dtype=np.float32)
    threads = .45 * np.sin(x * 1.7) + .5 * np.cos(y * 1.45)
    shade = _noise(rng, x.shape, 2)
    stripe = np.minimum(x, 1024 - x)
    blue = ((abs(stripe - 72) < 18) | (abs(stripe - 113) < 6) | (abs(stripe - 40) < 4))
    color = _mix((224, 211, 180), (49, 84, 104), blue) + (18 * threads + 9 * shade)[..., None]
    return color, .78 + threads * .1, _normal(.38 * threads + .15 * shade)


def beech():
    """Longitudinal grain with open vessels, saw lines and a wavy cut."""
    rng = np.random.default_rng(62)
    shape = (1024, 2048)
    y, x = np.indices(shape, dtype=np.float32)
    broad, grain = [_noise(rng, shape, p) for p in (245, 1)]
    fleck = rng.standard_normal((1024, 112), dtype=np.float32)
    fleck = np.asarray(Image.fromarray(fleck).resize((2048, 1024), Image.Resampling.BICUBIC))
    phase = .28 * y + 4 * broad + 1.3 * np.sin(.009 * x + .021 * y)
    late = np.maximum(np.sin(phase), 0) ** 5
    tone = .45 + .12 * broad + .1 * fleck + .06 * grain + .29 * late
    rgb = _mix((194, 130, 69), (97, 48, 29), tone)
    return rgb, .42 + .12 * tone, _normal(.08 * grain + .18 * fleck + .24 * late)


def hob():
    """Fine wipe streaks and broken fingerprints fixed to the ceramic glass."""
    rng = np.random.default_rng(777)
    shape = (1344, 2048)
    y, x = np.indices(shape, dtype=np.float32)
    haze, dust = [_noise(rng, shape, p) for p in (42, 1)]
    radial = np.hypot(x + 170, y - 940) + haze * 1.3
    wipe = rng.normal(0, .022, 3000).astype(np.float32)[radial.astype(int)]
    wiped = np.exp(-((radial - 690) / 203) ** 2) * wipe
    mark = np.zeros_like(x)
    for cx, cy in ((135, 760), (168, 781), (925, 86), (1795, 205), (1863, 233), (1850, 270)):
        d = np.hypot(x - cx, (y - cy) * .68)
        mark += np.maximum(0, 1 - d / 24) * (.75 + .35 * np.sin(d * 2.45 + .32 * haze))
    ring = np.exp(-abs(np.hypot(x - 301, y - 720) - 114 + haze) / 3.2) * np.clip(haze + .42, 0, 1)
    film = .16 * ring + .22 * mark + wiped + .012 * haze + .008 * dust
    color = _mix((47, 53, 56), (113, 118, 115), .23 + film)
    # Worn screen-printed zone, beside the existing pair of rear burner rings.
    dx, dy = x - 455, y - 899
    circle = abs(np.hypot(dx, dy) - 225.)
    line = np.clip(1.66 - circle, 0, 1)
    cross = (np.minimum(abs(dx), abs(dy)) < 1.35) & (np.maximum(abs(dx), abs(dy)) < 23.)
    ink = np.maximum(cross, line) * np.clip(.62 + .08 * haze + .12 * dust, 0, 1)
    color = _mix(color, (149, 149, 137), ink)
    return color, .28 + film + .055 * ink, _normal(.008 * dust + .1 * ring)


def molded():
    """Fine tool marks and burnished handling on injection-molded nylon."""
    rng = np.random.default_rng(712)
    shape = (1024, 1024)
    grain, stipple, variation = [_noise(rng, shape, p) for p in (1, 3, 78)]
    marks = Image.new("L", shape)
    draw = ImageDraw.Draw(marks)
    for _ in range(58):
        x, y = rng.integers(1024, size=2)
        draw.line((x, y, x + rng.integers(47, 412), y + rng.integers(-44, 52)), 140, 2)
    scratches = np.asarray(marks) / np.float32(255)
    tone = .5 + .25 * grain + .24 * stipple + .098 * variation + .52 * scratches
    color = _mix((60, 91, 95), (106, 131, 129), tone)
    rough = .44 + .062 * stipple + .026 * variation + .15 * scratches
    return color, rough, _normal(.095 * grain + .08 * stipple - .21 * scratches)


def enamel():
    """Very fine injection texture on the light finger housings."""
    rng = np.random.default_rng(245)
    shape = (512, 512)
    grain, polish = [_noise(rng, shape, pitch) for pitch in (1, 36)]
    tone = .43 + grain * .18 + polish * .09
    color = _mix((202, 201, 193), (231, 230, 224), tone)
    return color, .308 + .03 * grain + .057 * polish, _normal(.032 * grain)
