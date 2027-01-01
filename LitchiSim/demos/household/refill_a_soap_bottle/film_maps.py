"""Procedural textures of the washstand film. Every map is deterministic, tileable where it repeats, and optical only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

from litchisim.render.finish import normal_map, save_map
from litchisim.render.ovrtx.solids import smoothstep

COUNTER = (1.12, .68)                       # metres covered by the counter maps
GLAZE = .9                                  # metres covered by one repeat of the tile glaze
SHELL, STEEL, LINEN, PLASTER = .16, .12, .08, 1.2


def noise(rng, shape, sigma):
    """Unit-variance tileable noise with ``sigma`` pixels per axis, filtered on a coarser grid when it is broad."""
    sigma = np.broadcast_to(np.asarray(sigma, float), 2)
    small = [max(8, int(np.ceil(n / max(1, int(s / 4))))) for n, s in zip(shape, sigma)]
    f = gaussian_filter(rng.standard_normal(small, np.float32), sigma * small / np.array(shape), mode="wrap")
    if tuple(small) != tuple(shape):
        grid = np.meshgrid(*[np.arange(n) * s / n for n, s in zip(shape, small)], indexing="ij")
        f = map_coordinates(f, grid, order=1, mode="grid-wrap")
    return (f - f.mean()) / f.std()


def step(x, lo, hi):
    return smoothstep((x - lo) / (hi - lo))


def mix(a, b, w):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return a + (b - a) * np.clip(w, 0, 1)[..., None]


def counter(out):
    """Oiled oak staves along x: open pores, glue lines, a dried ring and a duller patch where hands work."""
    rng = np.random.default_rng(17)
    h, w = 2488, 4096
    pitch = COUNTER[0] / w * 1e3                                # millimetres per pixel
    y, x = np.meshgrid(np.arange(h) * pitch, np.arange(w) * pitch, indexing="ij")
    rows = 11
    row = np.minimum((y / (h * pitch) * rows).astype(int), rows - 1)
    across = y - (row + .5) * h * pitch / rows
    tone, shift, seam, ring = (np.zeros((h, w), np.float32) for _ in range(4))
    for r in range(rows):
        ends = np.cumsum(np.r_[-rng.uniform(40, 420), rng.uniform(330, 620, 6)])
        band = row[:, 0] == r
        k = np.searchsorted(ends, x[0])
        tone[band] = rng.normal(0, 1, 9)[k]
        shift[band] = rng.uniform(0, 4000, 9)[k]
        ring[band] = rng.uniform(-60, 60, 9)[k]
        seam[band] = np.exp(-(np.abs(x[0][:, None] - ends).min(1) / .22) ** 2)
    seam = np.maximum(seam, np.exp(-((h * pitch / rows / 2 - np.abs(across)) / .20) ** 2))
    drift = noise(rng, (h, w), (30, 700)) * 5 + noise(rng, (h, w), (12, 240)) * 1.3
    radius = np.hypot(across + ring + drift, (x + shift) % 900 * .035 - 14)
    growth = .5 + .5 * np.sin(radius * 2 * np.pi / 4.6 + noise(rng, (h, w), (3, 160)) * .7)
    fibre = noise(rng, (h, w), (.8, 46))
    coarse = noise(rng, (h, w), (2.0, 130))
    pores = step(noise(rng, (h, w), (.75, 13)) + .8 * growth, 1.75, 2.7)
    colour = mix((.40, .275, .175), (.60, .445, .30), .46 + .15 * tone + .22 * (growth - .5) + .07 * fibre + .07 * coarse)
    colour *= (1 - .42 * pores)[..., None] * (1 - .62 * seam)[..., None]
    mark = np.abs(np.hypot(x - 845, y - 205) - 34)              # left by a wet tumbler, clear of the bottles
    mark = np.exp(-(mark / 1.3) ** 2) * step(noise(rng, (h, w), (50, 50)), -1.1, .4)
    colour = mix(colour, colour * 1.22, .5 * mark)
    wear = step(noise(rng, (h, w), (260, 420)), -.4, 1.3)
    rough = .33 + .09 * wear + .16 * pores + .03 * fibre + .10 * mark + .2 * seam
    height = -.045 * pores - .10 * seam + .004 * fibre + .006 * growth
    return dict(colour=save_map(out / "counter.png", colour), rough=save_map(out / "counter_r.png", rough),
                normal=save_map(out / "counter_n.png", normal_map(height, pitch)))


def frosted(out):
    """The receiver's etched skin over (turn, height): ground body, clear neck, a clear foot that shows the soap, thumb marks."""
    rng = np.random.default_rng(23)
    h, w = 2560, 4096
    z = (1 - (np.arange(h) + .5) / h)[:, None] * 102            # millimetres above the base
    wander = noise(rng, (h, w), (60, 60)) * .35
    etched = step(z + 2 * wander, 14.5, 18.5) * (1 - step(z + wander, 83, 90.5))
    grain = noise(rng, (h, w), (3.2, 3.2)) + .6 * noise(rng, (h, w), (1.5, 1.5))
    cloud = noise(rng, (h, w), (130, 130))
    marks = np.zeros((h, w), np.float32)
    for _ in range(6):
        cy, cx, a = rng.uniform(.30, .72) * h, rng.uniform(0, w), rng.uniform(-.6, .6)
        yy, xx = np.ogrid[:h, :w]
        dx, dy = (xx - cx + w / 2) % w - w / 2, yy - cy
        u, v = (np.cos(a) * dx + np.sin(a) * dy) / 190, (np.cos(a) * dy - np.sin(a) * dx) / 250
        rr = np.hypot(u, v)
        marks = np.maximum(marks, (1 - step(rr, .72, 1.05)) * (.62 + .38 * np.sin(rr * 40 + 2.2 * u + 1.6 * grain)))
    rough = .045 + etched * (.375 + .020 * cloud + .012 * grain - .070 * marks)
    height = etched * grain * .0011 * (1 - .5 * marks)
    pitch = 166.5 / w
    lit = 1 - etched * (.115 + .012 * cloud - .05 * marks)       # the ground skin also scatters a little light back
    return dict(rough=save_map(out / "frosted_r.png", rough), clear=save_map(out / "frosted_t.png", lit),
                normal=save_map(out / "frosted_n.png", normal_map(height, pitch)))


def handled_glass(out):
    """Faint smears and wiped streaks of a clear bottle over (turn, height)."""
    rng = np.random.default_rng(29)
    h, w = 2048, 3072
    smear = step(noise(rng, (h, w), (70, 40)) + .5 * noise(rng, (h, w), (4, 90)), .5, 2.4)
    specks = step(noise(rng, (h, w), (2.2, 2.2)), 3.1, 3.8)
    return dict(rough=save_map(out / "handled_r.png", .035 + .13 * smear + .25 * specks))


def label(out):
    """The printed paper label: the original wording, letterpress ink, fibres and a lifted, damp corner."""
    rng = np.random.default_rng(31)
    w, h = 1792, 2304                                           # 42 x 54 mm
    ink = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(ink)
    d.rounded_rectangle((70, 70, w - 70, h - 70), 40, outline=255, width=9)
    d.rounded_rectangle((96, 96, w - 96, h - 96), 28, outline=255, width=3)

    def line(y, text, size, gap=0.):
        font = ImageFont.load_default(size)
        widths = [d.textlength(c, font=font) + gap * size for c in text]
        x = (w - sum(widths) + gap * size) / 2
        for c, advance in zip(text, widths):
            d.text((x, y), c, font=font, fill=255, anchor="lm")
            x += advance
    line(330, "BOTANICAL", 104, .26)
    line(770, "HAND", 340, .06)
    line(1125, "WASH", 340, .06)
    line(1660, "REFILL SERIES", 104, .12)
    line(1880, "180 mL", 92, .06)
    d.line((w * .27, 1450, w * .73, 1450), fill=255, width=9)
    for side in (-1, 1):                                        # a sprig on either side of the rule
        for k in range(5):
            x = w / 2 + side * (70 + 62 * k)
            d.ellipse((x - 25, 1424 - 34 * (k % 2) - 12, x + 25, 1424 - 34 * (k % 2) + 12), fill=230)
    ink = np.asarray(ink.filter(ImageFilter.GaussianBlur(1.1)), np.float32) / 255
    fibre = noise(rng, (h, w), (1.2, 9)) + noise(rng, (h, w), (8, 1.3))
    ink = ink * (1 - .30 * step(noise(rng, (h, w), (1.6, 1.6)), 1.1, 2.6))
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    edge = np.minimum.reduce([xx, w - xx, yy, h - yy]) + 9 * noise(rng, (h, w), (14, 14))
    damp = step(noise(rng, (h, w), (150, 190)) + 1.6 * step(yy / h + .35 * xx / w, .92, 1.32), 1.1, 1.9)
    paper = mix((.865, .835, .745), (.80, .755, .64), .22 + .10 * fibre + .75 * (1 - step(edge, 0, 60)) + .35 * damp)
    colour = mix(paper, (.105, .165, .125), .93 * ink)
    height = .004 * fibre - .010 * ink
    return dict(colour=save_map(out / "label.png", colour), rough=save_map(out / "label_r.png", .72 - .16 * ink - .12 * damp),
                normal=save_map(out / "label_n.png", normal_map(height, 42 / w)))


def glaze(out):
    """Hand-dipped tile glaze: pooling tone, a rippled skin and pinholes."""
    rng = np.random.default_rng(37)
    n = 3072
    pitch = GLAZE / n * 1e3
    pool, patch = noise(rng, (n, n), (85, 85)), noise(rng, (n, n), (24, 24))
    holes = step(noise(rng, (n, n), (1.5, 1.5)), 3.3, 4.0)
    colour = mix((.520, .600, .560), (.760, .800, .755), .50 + .20 * pool + .07 * patch)
    colour *= (1 - .5 * holes)[..., None]
    height = .10 * noise(rng, (n, n), (46, 46)) + .018 * noise(rng, (n, n), (13, 13)) - .05 * holes
    return dict(colour=save_map(out / "glaze.png", colour), rough=save_map(out / "glaze_r.png", .12 + .025 * patch + .3 * holes),
                normal=save_map(out / "glaze_n.png", normal_map(height, pitch, wrap=True)))


def shell(out):
    """Moulded polymer: fine spark texture, polished where it is handled, hairline scuffs."""
    rng = np.random.default_rng(41)
    n = 2048
    pitch = SHELL / n * 1e3
    grain = noise(rng, (n, n), (1.7, 1.7))
    touch = step(noise(rng, (n, n), (110, 110)), -.2, 1.6)
    scuff = step(noise(rng, (n, n), (.8, 60)), 3.0, 3.8)
    return dict(rough=save_map(out / "shell_r.png", .43 - .10 * touch + .025 * grain + .12 * scuff),
                normal=save_map(out / "shell_n.png", normal_map(.0035 * grain - .004 * scuff, pitch, wrap=True)))


def steel(out):
    rng = np.random.default_rng(43)
    n = 1024
    return dict(rough=save_map(out / "steel_r.png", .20 + .035 * noise(rng, (n, n), (.7, 60)) + .05 * noise(rng, (n, n), (50, 50))))


def linen(out):
    """Waffle-woven cotton."""
    rng = np.random.default_rng(47)
    n = 1536
    pitch = LINEN / n * 1e3
    a = np.arange(n) * 2 * np.pi / n
    cell = 14
    weave = np.maximum(np.cos(a * cell)[:, None], np.cos(a * cell)[None])
    thread = .5 * np.sin(a * 120)[:, None] + .5 * np.sin(a * 120)[None]
    height = .30 * weave + .07 * thread + .09 * noise(rng, (n, n), (5, 5)) + .03 * noise(rng, (n, n), (1.5, 1.5))
    colour = mix((.70, .66, .58), (.86, .83, .76), .62 + .20 * weave + .08 * noise(rng, (n, n), (7, 7)))
    return dict(colour=save_map(out / "linen.png", colour), normal=save_map(out / "linen_n.png", normal_map(height, pitch, wrap=True)))


def plaster(out):
    rng = np.random.default_rng(53)
    n = 1024
    pitch = PLASTER / n * 1e3
    height = .25 * noise(rng, (n, n), (9, 14)) + .05 * noise(rng, (n, n), (1.5, 1.5))
    return dict(normal=save_map(out / "plaster_n.png", normal_map(height, pitch, wrap=True)))


def build(out) -> dict:
    """Write every map to ``out`` and return the files by surface and channel; maps of this same source are reused."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index, source = out / "index.json", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    known = json.loads(index.read_text()) if index.is_file() else {}
    if known.get("source") != source:
        made = {make.__name__: make(out) for make in (counter, frosted, handled_glass, label, glaze, shell, steel, linen, plaster)}
        known = dict(source=source, maps={name: {channel: file.name for channel, file in files.items()} for name, files in made.items()})
        index.write_text(json.dumps(known, indent=1))
    return {name: {channel: out / file for channel, file in files.items()} for name, files in known["maps"].items()}
