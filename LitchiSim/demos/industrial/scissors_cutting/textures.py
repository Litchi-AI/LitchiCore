"""Procedural maps of the paper-cutting look, written beside the render layer that uses them."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy import fft

SHEET_TILE = 0.08       # metres covered by one tile of each map
BLADE_TILE = 0.10
BLADE_ZONES = (0.010, 0.045, 0.080)     # where the bevelled face, flat inner face and spine start across the tile
HANDLE_TILE = 0.12
RIVET = (-0.0097, 0.0604)   # pivot rivet in handle coordinates (y, z)


def noise(shape, low, high, seed, stretch=(1.0, 1.0)):
    """Tileable unit-variance noise between ``low`` and ``high`` cycles per tile; ``stretch`` elongates it along (y, x)."""
    fy = fft.fftfreq(shape[0], 1 / shape[0])[:, None] * stretch[0]
    fx = fft.rfftfreq(shape[1], 1 / shape[1])[None] * stretch[1]
    r = np.hypot(fy, fx)
    keep = np.exp(-(r / high) ** 2) * (1 - np.exp(-(r / low) ** 2)) / np.maximum(r, 1) ** 0.5
    white = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
    out = fft.irfft2(fft.rfft2(white, workers=4) * keep, s=shape, workers=4).astype(np.float32)
    return out / out.std()


def bumps(height, strength):
    """Tangent-space normals of a height map; ``strength`` scales the slope per pixel."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * strength
    dy = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) * strength
    n = np.dstack([-dx, -dy, np.ones_like(dx)])
    return n / np.linalg.norm(n, axis=2, keepdims=True) * 0.5 + 0.5


def strokes(shape, count, length, width, seed, bend=0.5, angle=None):
    """Curved fibres or straight scratches as a 0..1 coverage map; lengths and widths are pixel ranges."""
    rng = np.random.default_rng(seed)
    out = np.zeros(shape, np.uint8)
    t = np.linspace(-0.5, 0.5, 9)
    for _ in range(count):
        size = rng.uniform(*length)
        a = (rng.uniform(0, np.pi) if angle is None else rng.normal(*angle)) + bend * rng.normal() * t * 2
        step = np.c_[np.cos(a), np.sin(a)] * size / 9
        p = np.cumsum(step, 0) + rng.uniform(0, 1, 2) * shape[::-1]
        cv2.polylines(out, [np.round(p * 16).astype(np.int32)], False, int(rng.integers(90, 256)),
                      int(rng.integers(width[0], width[1] + 1)), cv2.LINE_AA, 4)
    return out.astype(np.float32) / 255


def fingerprint(size, seed):
    """One 0..1 ridge print of ``size`` pixels."""
    y, x = np.mgrid[-1:1:size * 1j, -1:1:size * 1j].astype(np.float32)
    wobble = noise((size, size), 1, 5, seed) * 0.05
    ridges = np.sin(2 * np.pi * 11 * (np.hypot(x * 1.25, (y - 0.15) * 0.9) + wobble)) > 0
    pad = np.clip((1 - np.hypot(x * 1.35, y)) * 4, 0, 1)
    return cv2.GaussianBlur(ridges.astype(np.float32), (0, 0), size / 260) * pad * np.clip(
        noise((size, size), 2, 14, seed + 1) * 0.35 + 0.65, 0, 1)


def stamp(target, patch, row, col, gain):
    h, w = patch.shape
    target[row:row + h, col:col + w] += gain * patch[:target.shape[0] - row, :target.shape[1] - col]


class Maps:
    """Writes maps on creation; every attribute is a path relative to the layer beside ``folder``."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True)
        self.sheet()
        self.blade()
        self.handle()
        self.shell()
        self.fixture()
        self.mat()
        self.ream()
        self.cloth()
        self.layout()
        self.ruler()

    def save(self, name, image):
        image = np.clip(image * 255 + 0.5, 0, 255).astype(np.uint8)
        cv2.imwrite(str(self.folder / f'{name}.png'), image[..., ::-1] if image.ndim == 3 else image,
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])
        setattr(self, name, Path(self.folder.name) / f'{name}.png')

    def copy(self, name, source, gain=(1.0, 1.0, 1.0), contrast=1.0):
        """A repository map, optionally regraded in sRGB."""
        image = cv2.imread(str(source))[..., ::-1] / 255.0
        mean = image.mean((0, 1))
        self.save(name, ((image - mean) * contrast + mean) * gain)

    def sheet(self):
        """Uncoated straw card: long fibres, cloudy formation and a felt surface, plus a band for the cut rim."""
        n = (4096, 4096)
        fine = strokes(n, 90000, (25, 100), (1, 2), 1)
        pale = strokes(n, 6500, (50, 170), (1, 3), 2, 0.5)
        dark = strokes(n, 2600, (12, 85), (1, 3), 3, 0.4)
        cloud, felt = noise(n, 6, 60, 4), noise(n, 120, 900, 5)
        tone = 1 + 0.022 * cloud + 0.018 * felt + 0.075 * (fine - 0.35) + 0.07 * pale
        colour = np.array([0.835, 0.725, 0.535], np.float32) * tone[..., None]
        colour = colour * (1 - 0.30 * dark[..., None] * np.array([0.75, 0.95, 1.1], np.float32))
        height = 0.9 * felt + 2.2 * cv2.GaussianBlur(fine, (0, 0), 1.2) + 5.0 * cv2.GaussianBlur(pale, (0, 0), 1.6)
        # The rim band spans u = 0.05..0.15: sheared plies run along the cut, brighter than the calendered face.
        ply = noise(n, 90, 1500, 6, (8.0, 1.0))[:, 200:620]
        colour[:, 200:620] = np.array([0.90, 0.82, 0.665], np.float32) * (1 + 0.10 * ply[..., None])
        height[:, 200:620] = 3 * ply
        self.save('sheet_color', colour)
        self.save('sheet_normal', bumps(height, 0.16))
        self.save('sheet_rough', 0.80 + 0.05 * felt - 0.10 * pale)

    def blade(self):
        """Satin steel with a honed edge. Columns run from the cutting edge to the spine, rows along the blade.

        The broad faces are bead-blasted over the cross grind and scatter widely, so a sheet of paper touching the blade
        does not continue in it as a mirror image. Only the honed bevel and the ride line of the inner face are bright.
        """
        n = (4096, 4096)
        px = n[1] / BLADE_TILE
        column = np.arange(n[1], dtype=np.float32)[None]
        grind = noise(n, 200, 2000, 11, (1.0, 26.0))
        coarse = noise(n, 40, 420, 12, (1.0, 14.0))
        blast = noise(n, 500, 1900, 16)
        scratch = strokes(n, 260, (120, 900), (1, 2), 13, 0.05)
        smear = np.clip(noise(n, 2, 14, 14, (0.6, 1.0)) * 0.5, 0, 1)
        hand = 1 + 0.025 * noise(n, 1, 7, 17)[:, :1]                    # the stone never keeps one exact width
        bevel, ride = (np.clip((width * hand * px - np.abs(column - start * px)) / 3, 0, 1)
                       for width, start in ((0.00085, BLADE_ZONES[0]), (0.00030, BLADE_ZONES[1])))
        honed = np.maximum(bevel, ride)
        ramp = 9.0 * np.clip(column - BLADE_ZONES[0] * px, 0, 0.00085 * px * hand)
        colour = np.array([0.60, 0.605, 0.61], np.float32) * (1 + 0.012 * coarse + 0.02 * blast - 0.06 * smear)[..., None]
        # The bevel darkens towards the face it was ground from, so it keeps a gradient even under the window.
        rise = np.clip((column / px - BLADE_ZONES[0]) / 0.00085, 0, 1) * bevel
        tone = (0.64 - 0.24 * rise + 0.24 * ride) * (1 + 0.012 * grind)
        colour = colour * (1 - honed)[..., None] + np.array([1.0, 0.995, 0.98], np.float32) * (tone * honed)[..., None]
        self.save('blade_color', colour)
        self.save('blade_metal', 0.45 + 0.35 * bevel - 0.25 * ride)
        self.save('blade_rough', (0.52 + 0.02 * grind + 0.012 * coarse + 0.05 * smear) * (1 - honed)
                  + (0.34 + 0.02 * grind + 0.06 * rise) * honed + 0.05 * scratch)
        self.save('blade_normal', bumps(grind * (1 - 0.8 * honed) + 0.5 * coarse * (1 - honed) + 0.8 * blast * (1 - honed)
                                        - 4 * scratch + ramp, 0.012))

    def handle(self):
        """Stoved enamel with bare metal at chips and on the slotted pivot rivet."""
        n = 4096
        scale = n / HANDLE_TILE
        y, x = np.mgrid[:n, :n].astype(np.float32)
        r = np.hypot(x - (RIVET[0] % HANDLE_TILE) * scale, (n - y) - (RIVET[1] % HANDLE_TILE) * scale) / scale
        rivet = np.clip((0.0031 - r) * scale / 3, 0, 1)
        seam = np.exp(-((r - 0.0032) / 0.00016) ** 2)
        chips = np.clip(noise((n, n), 40, 130, 31) * 3 - 13.0 + 2 * noise((n, n), 3, 12, 32), 0, 1)
        metal = np.maximum(rivet, chips)
        smear = np.clip(noise((n, n), 3, 24, 33) * 0.5, 0, 1)
        rings = 0.5 + 0.5 * np.sin(r * 2 * np.pi / 0.00011)
        paint = np.array([0.175, 0.205, 0.245], np.float32) * (1 + 0.05 * smear)[..., None]
        steel = np.array([0.74, 0.73, 0.70], np.float32) * (0.93 + 0.07 * rings)[..., None]
        colour = (paint * (1 - metal)[..., None] + steel * metal[..., None]) * (1 - 0.75 * seam)[..., None]
        print_ = np.zeros((n, n), np.float32)
        rng = np.random.default_rng(34)
        for i in range(14):
            stamp(print_, fingerprint(430, 40 + i), int(rng.integers(0, 3600)), int(rng.integers(0, 3600)), 1.0)
        peel = noise((n, n), 60, 260, 35)
        self.save('handle_color', colour)
        self.save('handle_metal', metal * (1 - seam))
        self.save('handle_rough', 0.31 + 0.08 * smear + 0.12 * print_ + 0.05 * metal)
        self.save('handle_normal', bumps(peel * 1.4 - 12 * chips - 10 * seam + 0.8 * rings * rivet, 0.02))

    def shell(self):
        """Moulded polymer: spark-eroded grain, rubbed patches and prints. Shared by the arm, hand and fingertips."""
        n = (2048, 2048)
        grain, smear = noise(n, 160, 900, 51), np.clip(noise(n, 2, 18, 52) * 0.5, 0, 1)
        print_ = np.zeros(n, np.float32)
        rng = np.random.default_rng(53)
        for i in range(10):
            stamp(print_, fingerprint(300, 60 + i), int(rng.integers(0, 1740)), int(rng.integers(0, 1740)), 1.0)
        self.save('shell_rough', 0.40 + 0.03 * grain - 0.09 * smear + 0.10 * print_)
        self.save('shell_normal', bumps(grain, 0.035))
        self.save('rubber_rough', 0.62 + 0.05 * grain + 0.10 * smear)
        self.save('rubber_normal', bumps(noise(n, 220, 700, 54), 0.10))

    def fixture(self):
        """Blackened steel, brushed along the first texture axis, with rubbed bright patches."""
        n = (2048, 2048)
        brushed = noise(n, 80, 900, 71, (1.0, 18.0))
        worn = np.clip(noise(n, 2, 12, 72) * 0.5, 0, 1)
        scratch = strokes(n, 70, (40, 300), (1, 1), 73, 0.06)
        colour = np.array([0.33, 0.335, 0.34], np.float32) * (1 + 0.03 * brushed + 0.10 * worn + 0.35 * scratch)[..., None]
        self.save('fixture_color', colour)
        self.save('fixture_rough', 0.42 + 0.03 * brushed - 0.08 * worn)
        self.save('fixture_normal', bumps(brushed - 3 * scratch, 0.02))

    def mat(self):
        """A 0.45 x 0.60 m self-healing mat: printed centimetre grid, scores, lint and scuffs."""
        h, w = 4096, 3072
        px = h / 600                                    # pixels per millimetre
        ink = np.zeros((h, w), np.uint8)

        def line(a, b, thick, level):
            cv2.line(ink, *(tuple(np.round(np.multiply(p, px) * 16).astype(int).tolist()) for p in (a, b)), level, thick,
                     cv2.LINE_AA, 4)
        for i in range(41):
            line((25 + 10 * i, 20), (25 + 10 * i, 580), 3 if i % 5 == 0 else 1, 235 if i % 5 == 0 else 150)
        for i in range(57):
            line((25, 20 + 10 * i), (425, 20 + 10 * i), 3 if i % 5 == 0 else 1, 235 if i % 5 == 0 else 150)
        for i in range(401):
            line((25 + i, 20), (25 + i, 20 - (6 if i % 10 == 0 else 4 if i % 5 == 0 else 2.5)), 1, 220)
        for i in range(561):
            line((25, 20 + i), (25 - (6 if i % 10 == 0 else 4 if i % 5 == 0 else 2.5), 20 + i), 1, 220)
        for a in (30, 45, 60):
            t = np.radians(a)
            line((25, 580), (25 + 400 * np.cos(t), 580 - 400 * np.sin(t)), 2, 200)
        for i in range(0, 56, 2):
            cv2.putText(ink, str(i), (int(8 * px), int((582 - 10 * i) * px)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 225, 2, cv2.LINE_AA)
        score = np.maximum(strokes((h, w), 420, (150, 2300), (1, 2), 81, 0.0, (0.0, 0.05)),
                           strokes((h, w), 420, (150, 2300), (1, 2), 82, 0.0, (np.pi / 2, 0.05)))
        score = np.maximum(score, strokes((h, w), 160, (100, 900), (1, 2), 83, 0.02))
        lint = strokes((h, w), 520, (4, 34), (1, 2), 84, 1.2)
        grain, scuff = noise((h, w), 300, 1400, 85), np.clip(noise((h, w), 2, 22, 86), -1.5, 2)
        ink = ink.astype(np.float32) / 255 * np.clip(0.80 + 0.14 * scuff - 0.7 * score, 0, 1)
        colour = np.array([0.175, 0.335, 0.300], np.float32) * (1 + 0.05 * grain + 0.055 * scuff)[..., None]
        colour = colour * (1 - 0.50 * ink)[..., None] + np.array([0.60, 0.70, 0.63], np.float32) * (0.50 * ink)[..., None]
        colour = colour + (0.075 * score + 0.42 * lint)[..., None]
        self.save('mat_color', colour)
        self.save('mat_rough', 0.56 + 0.04 * grain - 0.07 * scuff + 0.1 * score)
        self.save('mat_normal', bumps(grain - 4 * score + 5 * lint, 0.045))

    def ream(self):
        """Stacked sheet edges; rows are sheets."""
        rng = np.random.default_rng(91)
        rows = np.repeat(rng.normal(0, 1, 170), rng.integers(3, 10, 170))[:1024]
        rows = np.pad(rows, (0, 1024 - len(rows)), 'wrap')[:, None]
        gap = np.r_[0, np.abs(np.diff(rows[:, 0])) > 0][:, None]
        tone = 0.86 + 0.045 * rows - 0.30 * gap + 0.02 * noise((1024, 1024), 20, 300, 92, (6.0, 1.0))
        self.save('ream_color', tone[..., None] * np.array([1.0, 0.975, 0.92], np.float32))
        self.save('ream_normal', bumps(np.broadcast_to(3 * rows - 6 * gap, (1024, 1024)).astype(np.float32), 0.05))

    def cloth(self):
        """Plain-woven book cloth, 0.5 mm threads over a 40 mm tile, and a hand-ruled cover label."""
        n = 1920
        t = 2 * np.pi * 80 * np.arange(n, dtype=np.float32) / n
        warp, weft = np.abs(np.sin(t / 2))[None], np.abs(np.sin(t / 2))[:, None]
        over = np.sign(np.sin(t / 2))[None] * np.sign(np.sin(t / 2))[:, None]
        slub = noise((n, n), 4, 60, 101, (1.0, 10.0)) + noise((n, n), 4, 60, 102, (10.0, 1.0))
        height = np.where(over > 0, 1.6 * warp + 0.4 * weft, 0.4 * warp + 1.6 * weft) + 0.12 * slub
        self.save('cloth_rough', 0.80 - 0.07 * height + 0.02 * slub)
        self.save('cloth_normal', bumps(height, 0.9))
        h, w = 340, 520
        ink = np.zeros((h, w), np.uint8)
        cv2.rectangle(ink, (18, 18), (w - 18, h - 18), 200, 3, cv2.LINE_AA)
        for y in (130, 190, 250):
            cv2.line(ink, (60, y), (w - 60, y), 130, 2, cv2.LINE_AA)
        cv2.putText(ink, 'CARD 0.25', (70, 116), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.7, 230, 3, cv2.LINE_AA)
        cv2.putText(ink, 'straw', (70, 178), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, 220, 2, cv2.LINE_AA)
        paper = np.array([0.88, 0.84, 0.74], np.float32) * (1 + 0.012 * noise((h, w), 2, 30, 103))[..., None]
        self.save('label_color', paper * (1 - 0.8 * ink[..., None].astype(np.float32) / 255))

    def layout(self):
        """A4-ratio white sheet with a pencilled box net, rubbed-out lines, smudges and a fold."""
        h, w = 2048, 2902
        lead, ghost = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        x0, x1, y0, y1 = 210, 2690, 170, 1880          # inside the margins, which stay clear of the pad on top
        net = [((x0, 40), (x0, h - 40)), ((x1, 40), (x1, h - 40)), ((60, y0), (w - 60, y0)), ((60, y1), (w - 60, y1)),
               ((x0, y0), (x0 + 520, y0 + 300)), ((x1, y0), (x1 - 520, y0 + 300)), ((x0, y1), (x0 + 520, y1 - 300)),
               ((x1, y1), (x1 - 520, y1 - 300))]
        net += [((x0 + 124 * i, y1), (x0 + 124 * i, y1 + (60 if i % 5 == 0 else 32))) for i in range(21)]
        for a, b in net:
            cv2.line(lead, a, b, 190, 3, cv2.LINE_AA)
            cv2.line(ghost, (a[0] + 26, a[1] - 17), (b[0] + 26, b[1] - 17), 150, 5, cv2.LINE_AA)
        for text, at in (('180', (1380, 140)), ('124', (2715, 1010)), ('fold', (640, 2010))):
            cv2.putText(lead, text, at, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.6, 200, 4, cv2.LINE_AA)
        cloud, smudge = noise((h, w), 2, 9, 111), np.clip(noise((h, w), 2, 16, 112, (1.0, 2.0)) - 0.9, 0, 1)
        fold = np.exp(-((np.arange(w) - 2480 + 6 * np.sin(np.arange(w) / 90)) / 5.0) ** 2)[None]
        ink = 0.55 * lead / 255.0 + 0.07 * cv2.GaussianBlur(ghost, (0, 0), 5) / 255.0 + 0.016 * smudge + 0.06 * fold
        colour = np.array([0.890, 0.880, 0.850], np.float32) * (1 + 0.006 * cloud)[..., None]
        self.save('layout_color', colour * (1 - ink[..., None].astype(np.float32)))

    def ruler(self):
        """A 300 x 30 mm engraved steel rule."""
        h, w = 410, 4096
        px = w / 300
        ink = np.zeros((h, w), np.uint8)
        for i in range(291):
            size = 9 if i % 10 == 0 else 7 if i % 5 == 0 else 5
            x = int((5 + i) * px)
            cv2.line(ink, (x, h), (x, int(h - size * px)), 255, 2 if i % 10 else 3, cv2.LINE_AA)
            if i % 10 == 0:
                cv2.putText(ink, str(i // 10), (x + 8, int(h - 9.5 * px)), cv2.FONT_HERSHEY_DUPLEX, 1.1, 255, 2, cv2.LINE_AA)
        ink = ink.astype(np.float32) / 255
        brushed = noise((h, w), 30, 900, 95, (1.0, 30.0))
        self.save('ruler_color', np.array([0.72, 0.715, 0.70], np.float32) * ((1 + 0.03 * brushed) * (1 - 0.93 * ink))[..., None])
        self.save('ruler_metal', 1 - ink)
        self.save('ruler_rough', 0.33 + 0.04 * brushed + 0.2 * ink)
