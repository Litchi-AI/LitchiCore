"""The whiteboard before the wipe: an old board's history from the same field model, then today's notes.

Handwriting is a single-stroke print hand (cap height 1, x-height 0.55) put through a hand (writing.Hand): a round
or chisel tip, a dot where it lands, a tail where it leaves fast, a drying marker's fibre lines; now and then two
letters joined. The notes are a lesson whose middle column, with the last line still wet, is ``erase_block``. The
old board is scratches, two days of a meeting's notes aged into soft, broken ghosts and erased with the online
wipe's kernels, then weeks of quick wipes in arcs.
"""

import math

import numpy as np

from .field import smooth_noise
from .ink import BOARD, FELT_DARK, PARAMS, InkField
from .writing import STEP, Hand, arc, felt_forces, path_poses, turns

# Optical density (natural log) of a fresh film's middle against the 0.80 white of the face (the coffee ring
# adds 35% at the edges). The black takes a little more blue: its gloss mirrors the cool window, and at 3.2 it
# read blue-black on camera.
INK_OD = dict(black=(3.3, 3.3, 3.5), blue=(3.5, 2.2, 0.6), red=(0.13, 2.7, 3.0))  # red: orange of pink
WET_AGE = 1.0  # s from the last line's last stroke to the start of the wipe

# char: (advance, strokes); y = 0 baseline, 1 cap height, 0.55 x-height. A single-stroke print hand.
MARKER_GLYPHS = {
    " ": (0.34, []),
    "a": (0.56, [arc(0.24, 0.27, 0.19, 0.27, 25, 340), [(0.45, 0.55), (0.45, 0.06), (0.51, 0.0)]]),
    "b": (0.56, [[(0.07, 1.0), (0.07, 0.0)], arc(0.28, 0.27, 0.21, 0.27, 160, -160)]),
    "c": (0.48, [arc(0.25, 0.27, 0.21, 0.27, 40, 320)]),
    "d": (0.56, [arc(0.24, 0.27, 0.19, 0.27, 25, 340), [(0.45, 1.0), (0.45, 0.06), (0.51, 0.0)]]),
    "e": (0.52, [[(0.06, 0.29), (0.45, 0.29), (0.44, 0.40), (0.37, 0.51), (0.25, 0.55), (0.13, 0.51), (0.05, 0.39),
                  (0.04, 0.22), (0.09, 0.08), (0.20, 0.0), (0.33, 0.0), (0.44, 0.07)]]),
    "f": (0.42, [[(0.44, 0.92), (0.36, 1.0), (0.27, 0.98), (0.22, 0.88), (0.21, 0.60), (0.21, 0.0)],
                 [(0.04, 0.55), (0.40, 0.55)]]),
    "g": (0.56, [arc(0.24, 0.30, 0.19, 0.25, 25, 340),
                 [(0.45, 0.55), (0.45, -0.12), (0.38, -0.26), (0.23, -0.30), (0.08, -0.22)]]),
    "h": (0.49, [[(0.07, 1.0), (0.07, 0.0)],
                 [(0.07, 0.40), (0.14, 0.52), (0.23, 0.56), (0.33, 0.52), (0.38, 0.40), (0.38, 0.0)]]),
    "i": (0.24, [[(0.11, 0.54), (0.11, 0.0)], [(0.11, 0.76), (0.115, 0.775)]]),
    "k": (0.46, [[(0.07, 1.0), (0.07, 0.0)], [(0.38, 0.55), (0.09, 0.26), (0.40, 0.0)]]),
    "l": (0.26, [[(0.09, 1.0), (0.09, 0.08), (0.14, 0.0), (0.20, 0.01)]]),
    "m": (0.72, [[(0.06, 0.55), (0.06, 0.0)],
                 [(0.06, 0.40), (0.13, 0.52), (0.22, 0.56), (0.30, 0.52), (0.34, 0.40), (0.34, 0.0)],
                 [(0.34, 0.40), (0.41, 0.52), (0.50, 0.56), (0.58, 0.52), (0.62, 0.40), (0.62, 0.0)]]),
    "n": (0.48, [[(0.06, 0.55), (0.06, 0.0)],
                 [(0.06, 0.40), (0.13, 0.52), (0.22, 0.56), (0.32, 0.52), (0.37, 0.40), (0.37, 0.0)]]),
    "o": (0.54, [arc(0.26, 0.27, 0.22, 0.27, 90, 450)]),
    "p": (0.56, [[(0.07, 0.55), (0.07, -0.30)], arc(0.28, 0.27, 0.21, 0.27, 160, -160)]),
    "r": (0.40, [[(0.07, 0.55), (0.07, 0.0)],
                 [(0.07, 0.38), (0.13, 0.50), (0.22, 0.55), (0.31, 0.55), (0.37, 0.51)]]),
    "s": (0.46, [[(0.40, 0.48), (0.31, 0.55), (0.17, 0.55), (0.07, 0.47), (0.09, 0.36), (0.24, 0.29),
                  (0.38, 0.21), (0.41, 0.09), (0.31, 0.0), (0.14, 0.0), (0.04, 0.08)]]),
    "t": (0.40, [[(0.18, 0.86), (0.18, 0.08), (0.24, 0.0), (0.34, 0.02)], [(0.04, 0.55), (0.36, 0.55)]]),
    "u": (0.48, [[(0.06, 0.55), (0.06, 0.16), (0.11, 0.04), (0.21, 0.0), (0.31, 0.04), (0.37, 0.16)],
                 [(0.38, 0.55), (0.38, 0.0)]]),
    "v": (0.52, [[(0.03, 0.55), (0.25, 0.0), (0.47, 0.55)]]),
    "w": (0.74, [[(0.03, 0.55), (0.19, 0.0), (0.36, 0.42), (0.53, 0.0), (0.69, 0.55)]]),
    "x": (0.50, [[(0.04, 0.55), (0.45, 0.0)], [(0.45, 0.55), (0.04, 0.0)]]),
    "y": (0.50, [[(0.03, 0.55), (0.25, 0.02)],
                 [(0.47, 0.55), (0.25, 0.02), (0.15, -0.22), (0.10, -0.29), (0.03, -0.30)]]),
    "z": (0.50, [[(0.05, 0.55), (0.43, 0.55), (0.05, 0.0), (0.45, 0.0)]]),
    "A": (0.70, [[(0.04, 0.0), (0.34, 1.0), (0.64, 0.0)], [(0.15, 0.36), (0.53, 0.36)]]),
    "B": (0.66, [[(0.08, 1.0), (0.08, 0.0)],
                 [(0.08, 1.0), (0.33, 1.0), (0.44, 0.97), (0.50, 0.90), (0.52, 0.80), (0.49, 0.67), (0.40, 0.59),
                  (0.28, 0.56), (0.09, 0.55), (0.34, 0.54), (0.48, 0.50), (0.56, 0.41), (0.58, 0.28), (0.55, 0.13),
                  (0.46, 0.03), (0.33, 0.0), (0.08, 0.0)]]),
    "C": (0.68, [arc(0.35, 0.5, 0.30, 0.5, 50, 310, 24)]),
    "D": (0.70, [[(0.08, 1.0), (0.08, 0.0)],
                 [(0.08, 1.0)] + arc(0.25, 0.5, 0.36, 0.5, 90, -90, 18) + [(0.08, 0.0)]]),
    "F": (0.64, [[(0.56, 1.0), (0.08, 1.0), (0.08, 0.0)], [(0.08, 0.52), (0.46, 0.52)]]),
    "I": (0.40, [[(0.20, 1.0), (0.20, 0.0)], [(0.06, 1.0), (0.34, 1.0)], [(0.06, 0.0), (0.34, 0.0)]]),  # barred: not a 1
    "K": (0.66, [[(0.08, 1.0), (0.08, 0.0)], [(0.58, 1.0), (0.09, 0.44), (0.60, 0.0)]]),
    "L": (0.56, [[(0.08, 1.0), (0.08, 0.0), (0.52, 0.0)]]),
    "N": (0.72, [[(0.08, 0.0), (0.08, 1.0), (0.62, 0.0), (0.62, 1.0)]]),
    "O": (0.78, [arc(0.38, 0.5, 0.33, 0.5, 90, 450, 24)]),
    "P": (0.64, [[(0.08, 1.0), (0.08, 0.0)],
                 [(0.08, 1.0)] + arc(0.31, 0.76, 0.24, 0.24, 90, -90, 14) + [(0.08, 0.52)]]),
    "Q": (0.80, [arc(0.38, 0.5, 0.33, 0.5, 90, 450, 24), [(0.46, 0.24), (0.72, -0.04)]]),
    "R": (0.66, [[(0.08, 1.0), (0.08, 0.0)],
                 [(0.08, 1.0)] + arc(0.31, 0.76, 0.24, 0.24, 90, -90, 14) + [(0.10, 0.52), (0.58, 0.0)]]),
    "1": (0.40, [[(0.08, 0.80), (0.24, 1.0), (0.24, 0.0)]]),
    "2": (0.58, [[(0.06, 0.78), (0.14, 0.94), (0.29, 1.0), (0.44, 0.94), (0.50, 0.78), (0.45, 0.60),
                  (0.05, 0.0), (0.53, 0.0)]]),
    # two clockwise bowls that meet in a cusp pointing left
    "3": (0.58, [arc(0.27, 0.78, 0.21, 0.22, 150, -105, 14) + arc(0.28, 0.28, 0.25, 0.28, 105, -150, 18)]),
    "5": (0.58, [[(0.13, 1.0), (0.09, 0.55), (0.20, 0.61), (0.33, 0.62), (0.45, 0.57), (0.52, 0.45), (0.53, 0.30),
                  (0.49, 0.14), (0.39, 0.03), (0.26, 0.0), (0.13, 0.03), (0.05, 0.12)], [(0.13, 1.0), (0.49, 1.0)]]),
    ".": (0.20, [[(0.08, 0.01), (0.085, 0.025)]]),
    ",": (0.20, [[(0.10, 0.05), (0.09, -0.02), (0.05, -0.12)]]),
    ":": (0.20, [[(0.08, 0.40), (0.085, 0.415)], [(0.08, 0.01), (0.085, 0.025)]]),
    "!": (0.20, [[(0.09, 1.0), (0.09, 0.25)], [(0.09, 0.01), (0.095, 0.025)]]),
    "?": (0.52, [[(0.07, 0.80), (0.12, 0.93), (0.25, 1.0), (0.38, 0.97), (0.45, 0.86), (0.43, 0.72), (0.33, 0.62),
                  (0.26, 0.52), (0.25, 0.28)], [(0.25, 0.01), (0.255, 0.025)]]),
    "-": (0.56, [[(0.06, 0.45), (0.50, 0.45)]]),
    "+": (0.62, [[(0.06, 0.45), (0.54, 0.45)], [(0.30, 0.21), (0.30, 0.69)]]),
    "=": (0.60, [[(0.06, 0.60), (0.52, 0.60)], [(0.06, 0.34), (0.52, 0.34)]]),
    "/": (0.44, [[(0.40, 1.0), (0.04, -0.10)]]),
}


class MarkerHand(Hand):
    """Turns ideal polylines into marker strokes: dict(points (n, 2) face u, v, width (n,), ink (n,), od,
    dryness, wet).

    ``ink`` is the marker's flow (1 fresh, about 0.5 running dry), ``dryness`` how much of its fibre lines it
    skips. A stroke's ink follows the pen's dwell: it lands with a blot, slows and bears down at sharp
    corners, lifts with a smaller one and thins where it is fast."""

    overshoot, bow, head, head_deg = 0.004, 0.0012, 0.018, 28

    def __init__(self, rng, color, ink=1.0, dryness=0.0, width_mm=(2.2, 2.8), wobble_mm=0.5, tremor_mm=0.08, wet=0.0,
                 chisel_mm=None):
        super().__init__(rng, wobble_mm, tremor_mm)
        self.od, self.ink, self.dryness, self.wet = INK_OD[color], float(ink), float(dryness), float(wet)
        self.width = rng.uniform(*width_mm) * 1e-3  # this marker's tip
        # A chisel tip (its width and edge, mm) held at about 35 deg: the line is broad across the nib and thin
        # along it, so a quick hand's strokes swell and thin with their direction.
        self.chisel = None if chisel_mm is None else np.asarray(chisel_mm, float) * 1e-3

    def stroke(self, points, ink=None):
        pts, s, t, uv = self.path(points, 0.0004)
        n, rng = len(t), self.rng
        tip = self.width
        if self.chisel is not None:
            d = np.gradient(uv, axis=0)
            across = np.arctan2(d[:, 1], d[:, 0]) - math.radians(35 + rng.normal(0, 5))
            tip = self.chisel[0] * np.abs(np.sin(across)) + self.chisel[1] * np.abs(np.cos(across))
        uv = self.shake(uv, 12)
        length = t[-1]
        flow = self.ink if ink is None else ink
        # The pen lands with a dot (+10-40%); it leaves either slowly (a smaller dot) or fast, the line tapering
        # over its last 3-8 mm.
        dot = np.exp(-t / 0.0015)
        land = rng.uniform(0.1, 0.4) * dot
        lift, taper = np.zeros(n), np.ones(n)
        if rng.random() < 0.4 or length < 0.012:
            lift = rng.uniform(0.05, 0.25) * np.exp(-(length - t) / 0.0012)
        else:
            tail = rng.uniform(0.003, 0.008)
            taper = 1 - rng.uniform(0.35, 0.55) * np.clip((t - (length - tail)) / tail, 0.0, 1.0) ** 1.5
        # The pen's pressure: the line breathes along the stroke and from stroke to stroke (2-3 mm).
        press = np.clip(rng.normal(0, 0.06) + 0.08 * smooth_noise(rng, n, 30), -0.16, 0.16)
        q = flow * (1 + land + lift) * (0.6 + 0.4 * taper) * (1 + 0.5 * press)
        q = q * np.clip(1 + 0.07 * smooth_noise(rng, n, 10), 0.8, 1.2)
        width = np.clip(tip * (1 + press) * (1 + 0.2 * dot), 0.8 * tip, 1.25 * tip) * taper
        for k in np.flatnonzero(turns(pts) > math.radians(50)):  # sharp corners: the hand slows and bears down
            q *= 1 + rng.uniform(0.2, 0.4) * np.exp(-0.5 * ((t - s[k + 1]) / 0.0015) ** 2)
        if self.dryness > 0:  # a drying marker: thin patches along the stroke where the tip runs short
            thin = np.clip(smooth_noise(rng, n, 25) - 0.3, 0.0, None)
            q *= 1 - self.dryness * np.clip(thin, 0.0, 0.85)
        return dict(points=uv, width=width, ink=q, od=self.od, dryness=self.dryness, wet=self.wet)

    def text(self, text, u, v, height, slant_deg=6.0, join=0.35):
        """Strokes of ``text`` (``_x`` subscript, ``^x`` superscript) from baseline start (u, v): the line runs
        a little up- or downhill, its baseline, letter size and slant drift along it, and each letter has its
        own size, width, slant, tilt, baseline, spacing and shape; a glyph's strokes do not quite meet and its
        loops stop short or run past their start. Within a word letters run on into the next one now and then
        (``join``), as a quick hand does."""
        rng = self.rng
        slant0 = slant_deg + rng.normal(0, 2)
        rise = math.tan(math.radians(rng.normal(0, 0.8)))
        polys, x, mode, prev = [], 0.0, None, None  # prev: the last glyph's char and last polyline's index
        drift, size = smooth_noise(rng, 64, 12), 1 + 0.08 * smooth_noise(rng, 64, 16)
        lean = 4.0 * smooth_noise(rng, 64, 20)  # deg: the slant wanders along the line
        for ch in text:
            if ch in "_^":
                mode = ch
                continue
            scale, lift = (0.6, -0.18) if mode == "_" else (0.6, 0.55) if mode == "^" else (1.0, 0.0)
            mode = None
            advance, glyph = MARKER_GLYPHS[ch]
            at = min(int(x * 4), 63)
            # More than this (letters 10% apart, shapes pulled 5%, strokes 2.5% apart, loops left open) and o read
            # as u, d as cl, n as ri.
            g, wide = scale * size[at] * (1 + rng.normal(0, 0.08)), 1 + rng.normal(0, 0.08)
            rot = math.radians(rng.normal(0, 2.5))
            c, s_ = math.cos(rot), math.sin(rot)
            slant = math.tan(math.radians(slant0 + lean[at] + rng.normal(0, 3.0)))
            base = 0.07 * drift[at] + rng.normal(0, 0.03) + rise * x
            first = len(polys)
            for poly in glyph:
                p = np.asarray(poly, float) * [g * wide, g]
                if len(p) > 2:  # this letter's own shape: its points pulled a little, smoothly
                    jitter = rng.normal(0, 0.03 * g, (len(p) + 2, 2))
                    p += (jitter[:-2] + 2 * jitter[1:-1] + jitter[2:]) / 4
                    if np.linalg.norm(p[-1] - p[0]) < 0.15 * g:  # a loop: the pen runs on past its start
                        p = np.vstack([p, p[1:1 + int(rng.integers(0, 3))]])
                p = np.stack([p[:, 0] * c - p[:, 1] * s_, p[:, 0] * s_ + p[:, 1] * c], axis=1)
                p += rng.normal(0, 0.015, 2) * g
                p[:, 1] += lift + base
                p[:, 0] += x + p[:, 1] * slant
                polys.append(np.array([u, v]) + p * height)
            # A join runs from a letter ending low on its right into the next one's low first stroke (from a
            # letter ending on its left, like s, it crossed the letter).
            joined = (prev is not None and glyph and ch.islower() and prev[0].islower()
                      and MARKER_GLYPHS[prev[0]][1][-1][-1][0] > 0.6 * MARKER_GLYPHS[prev[0]][0] and rng.random() < join
                      and (polys[prev[1]][-1, 1] - v) / height < 0.3 and (polys[first][0, 1] - v) / height < 0.45
                      and np.linalg.norm(polys[first][0] - polys[prev[1]][-1]) < 0.6 * height)
            if joined:
                polys[prev[1]] = np.vstack([polys[prev[1]], polys[first]])  # one stroke over both
                polys[first] = None
            last = len(polys) - 1 if polys and polys[-1] is not None else (prev[1] if joined else None)
            prev = (ch, last) if glyph and last is not None else None
            # A broad tip needs room between letters (``track``: at the glyphs' own spacing a chisel's o and l
            # merged into d); letters crowd but do not run into each other.
            track = 0.4 * (self.width if self.chisel is None else self.chisel[0]) / height
            gap = advance * rng.uniform(1.05, 1.4) if ch == " " else advance * g * wide + track + rng.normal(0, 0.03)
            x += max(gap, 0.8 * advance * g * wide + track)
        return [self.stroke(p) for p in polys if p is not None]

    def box(self, u0, v0, u1, v1):
        """A box drawn in two strokes (top and right; left and bottom), corners overshooting."""
        o = self.rng.uniform(0.002, 0.006, 4)
        return [self.stroke([(u0 - o[0], v1), (u1, v1 + 0.001), (u1 + 0.001, v0 - o[1])]),
                self.stroke([(u0, v1 + o[2]), (u0 - 0.001, v0), (u1 + o[3], v0 - 0.001)])]


def loop_diagram(blue, u0=1.03, v0=0.68, size=0.045, k=0.84):
    """r -> (sum) -> [C] -> [P] -> y with the measured y fed back below to the sum's minus input; ``k`` scales
    it (1: 0.76 m wide)."""
    s, r = [], 0.024 * k
    at = lambda du, dv=0.0: (u0 + k * du, v0 + k * dv)  # noqa: E731
    c = np.array(at(0.10))  # the summing junction
    s += blue.text("r", *at(0.0, 0.012), size * 0.8 * k)
    s += blue.arrow(at(0.025), c - [r, 0])
    s.append(blue.stroke(arc(*c, r, r, 90, 450, 24)))
    s += blue.arrow(c + [r, 0], at(0.22))
    s += blue.text("e", *at(0.15, 0.012), size * 0.8 * k)
    for x0, name in ((0.22, "C"), (0.46, "P")):
        s += blue.box(*at(x0, -0.040), *at(x0 + 0.13, 0.040))
        s += blue.text(name, *at(x0 + 0.045, -0.022), size * k)
    s += blue.arrow(at(0.35), at(0.46))
    s += blue.text("u", *at(0.395, 0.012), size * 0.8 * k)
    s += blue.arrow(at(0.59), at(0.76))
    s += blue.text("y", *at(0.70, 0.014), size * 0.8 * k)
    s.append(blue.stroke([at(0.66), at(0.66, -0.11), at(0.10, -0.11)]))
    s += blue.arrow(at(0.10, -0.11), c - [0, r])
    s += blue.text("-", *at(0.112, -0.06), size * 0.8 * k)
    return s


def step_plot(hand, label, u0=0.10, v0=0.55, w=0.14, h=0.30):
    """A sketch of a step response: axes, the set point dashed, an overshooting y(t), labels."""
    s = hand.arrow((u0, v0 - 0.01), (u0, v0 + h), head=0.014) + hand.arrow((u0 - 0.01, v0), (u0 + w, v0), head=0.014)
    goal = v0 + 0.62 * h
    for a in np.arange(u0 + 0.005, u0 + w - 0.01, 0.022):  # the set point, dashed
        s.append(hand.stroke([(a, goal), (a + 0.011, goal + 0.0005)]))
    t = np.linspace(0, 1, 40)
    y = 1 - np.exp(-4.0 * t) * (np.cos(11 * t) + 4.0 / 11 * np.sin(11 * t))
    s.append(hand.stroke(np.c_[u0 + 0.004 + (w - 0.02) * t, v0 + 0.62 * h * y]))
    s += label.text("y", u0 + 0.012, v0 + h - 0.03, 0.035)
    s += label.text("t", u0 + w - 0.01, v0 - 0.045, 0.035)
    return s


def marker_notes(rng, text):
    """Today's notes from ``text``: title, the bullets of the middle column (erase_block, with a tick by the
    second), a boxed formula, the footer and the wet line, written last."""
    # Black in chisel-tip markers: a 2.5 mm round tip's line is under 3 px on camera and read as pencil.
    black, blue = MarkerHand(rng, "black", chisel_mm=(4.2, 1.6)), MarkerHand(rng, "blue", ink=0.95, width_mm=(2.6, 3.0))
    red = MarkerHand(rng, "red", ink=0.7, dryness=0.65)  # running dry: fibre lines and thin patches
    title = MarkerHand(rng, "black", chisel_mm=(6.0, 2.2))
    words, u, v, size, slant = text["title"]
    s = title.text(words, u, v, size, slant_deg=slant)
    s.append(red.line((0.12, 1.021), (0.97, 1.015)))
    s += step_plot(blue, black)
    for k, line in enumerate(text["bullets"]):
        st = black.text(line, 0.42 + rng.normal(0, 0.006), 0.845 - 0.085 * k + rng.normal(0, 0.003), 0.042)
        s += st
        if k == 1:  # a tick by the second line
            end = min(max(p["points"][:, 0].max() for p in st) + 0.02, 0.84)
            v = 0.845 - 0.085 * k
            s.append(red.stroke([(end, v + 0.015), (end + 0.015, v - 0.002), (end + 0.045, v + 0.042)]))
    s += blue.text(*text["formula"])
    s += red.box(1.08, 0.855, 1.62, 0.945)
    s += loop_diagram(blue)
    s += black.text(*text["footer"])
    wet = MarkerHand(rng, "blue", wet=math.exp(-WET_AGE / BOARD["tau_dry"]))
    s += wet.text(*text["wet"])
    return s


def scratches(rng, n=40):
    """Hairline scratches in the coating: straight or a little curved, 2-25 cm."""
    out = []
    for _ in range(n):
        c = np.array([rng.uniform(0.02, 1.68), rng.uniform(0.29, 1.14)])
        length, angle = rng.uniform(0.02, 0.25), rng.uniform(0, math.pi)
        d = np.array([math.cos(angle), math.sin(angle)])
        bend = rng.normal(0, 0.01)
        t = np.linspace(-0.5, 0.5, 12)[:, None]
        pts = c + t * length * d + (1 - 4 * t**2) * bend * np.array([-d[1], d[0]])
        out.append(dict(points=pts, width=np.full(len(pts), rng.uniform(0.00015, 0.0004)), depth=rng.uniform(0.4, 1.0)))
    return out


def old_writing(rng, day, old_notes):
    """One day of an old meeting's notes (``old_notes[day]``: (text, u, v, cap height, ink) rows), placed a
    little differently each time; a sketch of boxes and an arrow on the first."""
    strokes = []
    for words, u, v, size, colour in old_notes[day]:
        hand = MarkerHand(rng, colour, ink=rng.uniform(0.7, 1.0))
        strokes += hand.text(words, u + rng.normal(0, 0.01), v + rng.normal(0, 0.005), size)
    if day == 0:  # API -> DB, boxed
        hand = MarkerHand(rng, "black", ink=0.9)
        for u0, name in ((0.62, "API"), (0.90, "DB")):
            strokes += hand.box(u0, 0.50, u0 + 0.16, 0.58) + hand.text(name, u0 + 0.03, 0.52, 0.04)
        strokes += hand.arrow((0.79, 0.54), (0.89, 0.54))
    return strokes


def erase_marker_board(L, field, rng, force=(4.0, 9.0), skip=0.0):
    """One person wiping the whole board with back-and-forth bands of STEP steps that run past the face's
    ends, the bands wandering by a centimetre or two. Each band bows like an arm's sweep, the same way all day
    (one arm: the bands' overlap does not open), and the felt turns along it."""
    step = L.ERASER["felt_length"] * (1 - rng.uniform(0.3, 0.45))
    bow = rng.choice([-1.0, 1.0]) * rng.uniform(0.01, 0.025)  # m at the middle of a band
    for k in range(int(0.95 / step) + 1):
        if rng.random() < skip:  # a band nobody wiped
            continue
        sag = bow + rng.uniform(-0.004, 0.004)
        for _ in range(2):  # there and back: little of the old film is left but its ghost
            a = np.arange(-0.05, 1.80, STEP)
            if rng.random() < 0.5:
                a = a[::-1]
            n = len(a)
            x = (a - 0.875) / 0.925
            v = 1.12 - k * step + rng.normal(0, 0.006) + sag * (1 - x * x) + 0.008 * smooth_noise(rng, n, 0.3 / STEP)
            yaw = np.arctan(np.gradient(v, a)) + math.radians(3) * smooth_noise(rng, n, 0.3 / STEP)
            field.wipe_path(path_poses(L, a, v, yaw), felt_forces(L, rng.uniform(*force), rng.uniform(-0.5, 0.5)))


def smudge_board(L, field, rng, strokes=24, force=(3.0, 8.0), length=(0.3, 0.8), radius=(0.5, 1.5)):
    """Weeks of quick wipes after: short strokes there and back anywhere on the board, each an arc of an arm's
    swing (radius 0.5-1.5 m) heading anywhere within 40 deg of the horizontal, with a nearly clean felt. Each
    takes most of the old haze where it passes and leaves its own faint marks, so the board's old wiping is
    faint and irregular, not bands."""
    for _ in range(strokes):
        s = np.arange(0.0, rng.uniform(*length), STEP)
        heading = rng.uniform(-math.radians(40), math.radians(40)) + (math.pi if rng.random() < 0.5 else 0.0)
        bend = rng.choice([-1.0, 1.0]) / rng.uniform(*radius)
        theta = heading + bend * s
        u = rng.uniform(-0.05, 1.75) + (np.sin(theta) - math.sin(heading)) / bend
        v = rng.uniform(0.24, 1.18) - (np.cos(theta) - math.cos(heading)) / bend
        yaw = theta + math.radians(3) * smooth_noise(rng, len(s), 0.2 / STEP)
        forces = felt_forces(L, rng.uniform(*force), rng.uniform(-0.5, 0.5))
        for back in (False, True):
            k = slice(None, None, -1) if back else slice(None)
            field.wipe_path(path_poses(L, u[k], v[k], yaw[k]), forces)


def dirty_ink_felt(L, rng, share, l_max):
    """(cells, 3) ink worked into an eraser in daily use: ``share`` of capacity on average, more in the outer
    strips (they lead the strokes), mostly black and blue."""
    nx, ny = L.FELT["nx"], L.FELT["ny"]
    strips = 0.7 + 0.8 * np.abs(np.linspace(-1, 1, nx)) ** 2 + 0.15 * rng.standard_normal(nx)
    pattern = np.clip(strips[:, None] * (1 + 0.08 * smooth_noise(rng, ny, 4)[None, :])
                      + 0.04 * rng.standard_normal((nx, ny)), 0.3, 2.0).ravel()
    mix = 0.5 * np.array(INK_OD["black"]) + 0.35 * np.array(INK_OD["blue"]) + 0.15 * np.array(INK_OD["red"])
    load = l_max * share * (pattern / pattern.mean())[:, None] * (mix / mix.mean())[None, :]
    return load.astype(np.float32)


def marker_board(L, text, seed=0, days=2, felt_load=None, device="cuda:0"):
    """The board and eraser at the start of the wipe: InkField.set_state arrays (F, S, H, M, G, b, a, and the
    felt's load: ``felt_load`` of its capacity, by default a felt that looks 0.6 dark)."""
    felt_load = 0.6 * FELT_DARK / PARAMS["l_max"] if felt_load is None else felt_load
    field = InkField(L.grid(), L.board_frame()[:3], L.felt_spec(), params=dict(mu=L.FELT["friction_board"]), device=device)
    field.make_texture()
    rng = np.random.default_rng(seed)
    field.scratch(scratches(rng))
    l_max = field.params["l_max"]
    for day in range(days):
        field.write(old_writing(rng, day, text["old"]))
        field.age(day)
        field.felt_texture(100 + day)  # whichever eraser was at hand that day
        field.set_state(load=dirty_ink_felt(L, rng, rng.uniform(0.04, 0.07), l_max))
        field.reset_felt()
        erase_marker_board(L, field, rng)
    field.felt_texture(102)
    field.set_state(load=dirty_ink_felt(L, rng, 0.02, l_max))
    field.reset_felt()
    smudge_board(L, field, rng)
    field.M.zero_()  # the old wipes' gloss loss is the coating's (part of the board's own look)
    field.felt_texture(seed)
    field.write(marker_notes(rng, text))
    return dict(field.state_dict(), load=dirty_ink_felt(L, rng, felt_load, l_max))
