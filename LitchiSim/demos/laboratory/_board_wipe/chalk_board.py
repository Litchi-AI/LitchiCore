"""The chalkboard before the wipe: an old board's history from the same field model, then today's lesson.

Handwriting is a small single-stroke font (cap height 1, x-height 0.55) put through a hand (writing.Hand): the
line's drift, each letter's own size, width, slant, tilt, baseline and spacing, strokes that do not quite meet. The
chalk's worn elliptic tip makes a stroke's width follow its pressure and direction; the pressure lands heavy, bears
down at corners, skips now and then and lifts off into a sparse tail. The lesson is a title, mechanics formulas and
an incline force diagram. The old board is ``days`` of random writing, each erased by synthetic felt passes
(uniform cell forces with a random tilt) with the online wipe's kernels, so ghosts (E), residual smears (C) and the
felt's load are consistent with it; the last pass is the duty student's, with a clean eraser.
"""

import math

import numpy as np

from .chalk import FELT_WHITE, ChalkField
from .field import smooth_noise
from .writing import STEP, Hand, arc, felt_forces, path_poses, turns

# char: (advance, strokes); y = 0 baseline, 1 cap height
CHALK_GLYPHS = {
    "a": (0.58, [arc(0.25, 0.27, 0.21, 0.27, 15, 375), [(0.47, 0.54), (0.47, 0.07), (0.53, 0.0)]]),
    "c": (0.48, [arc(0.25, 0.27, 0.21, 0.27, 40, 320)]),
    "f": (0.42, [[(0.44, 0.92), (0.36, 1.0), (0.27, 0.98), (0.22, 0.88), (0.21, 0.6), (0.21, -0.02)],
                 [(0.04, 0.55), (0.40, 0.55)]]),
    "g": (0.58, [arc(0.25, 0.30, 0.21, 0.25, 15, 375),
                 [(0.47, 0.54), (0.47, -0.12), (0.40, -0.26), (0.24, -0.30), (0.09, -0.22)]]),
    "i": (0.24, [[(0.11, 0.54), (0.11, 0.0)], [(0.11, 0.76), (0.115, 0.775)]]),
    "m": (0.72, [[(0.06, 0.55), (0.06, 0.0)],
                 [(0.06, 0.40), (0.13, 0.52), (0.22, 0.56), (0.30, 0.52), (0.34, 0.40), (0.34, 0.0)],
                 [(0.34, 0.40), (0.41, 0.52), (0.50, 0.56), (0.58, 0.52), (0.62, 0.40), (0.62, 0.0)]]),
    "n": (0.48, [[(0.06, 0.55), (0.06, 0.0)],
                 [(0.06, 0.40), (0.13, 0.52), (0.22, 0.56), (0.32, 0.52), (0.37, 0.40), (0.37, 0.0)]]),
    "o": (0.54, [arc(0.26, 0.27, 0.22, 0.27, 90, 450)]),
    "s": (0.46, [[(0.40, 0.48), (0.31, 0.55), (0.17, 0.55), (0.07, 0.47), (0.09, 0.36), (0.24, 0.29),
                  (0.38, 0.21), (0.41, 0.09), (0.31, 0.0), (0.14, 0.0), (0.04, 0.08)]]),
    "t": (0.40, [[(0.18, 0.84), (0.18, 0.08), (0.24, 0.0), (0.34, 0.02)], [(0.04, 0.55), (0.36, 0.55)]]),
    "v": (0.52, [[(0.02, 0.55), (0.25, 0.0), (0.48, 0.55)]]),
    "x": (0.50, [[(0.03, 0.55), (0.45, 0.0)], [(0.45, 0.55), (0.03, 0.0)]]),
    "F": (0.66, [[(0.58, 1.0), (0.10, 1.0), (0.10, 0.0)], [(0.10, 0.52), (0.47, 0.52)]]),
    "N": (0.76, [[(0.10, 0.0), (0.10, 1.0), (0.64, 0.0), (0.64, 1.0)]]),
    "μ": (0.58, [[(0.08, 0.55), (0.08, -0.28)], [(0.08, 0.16), (0.14, 0.03), (0.26, 0.0), (0.38, 0.06), (0.45, 0.2)],
                 [(0.45, 0.55), (0.45, 0.07), (0.51, 0.0)]]),
    "θ": (0.52, [arc(0.25, 0.5, 0.2, 0.5, 90, 450), [(0.07, 0.5), (0.43, 0.5)]]),
    "Σ": (0.66, [[(0.58, 1.0), (0.08, 1.0), (0.38, 0.5), (0.08, 0.0), (0.58, 0.0)]]),
    "0": (0.56, [arc(0.27, 0.5, 0.22, 0.5, 90, 450)]),
    "1": (0.40, [[(0.08, 0.80), (0.24, 1.0), (0.24, 0.0)]]),
    "2": (0.58, [[(0.06, 0.78), (0.14, 0.94), (0.29, 1.0), (0.44, 0.94), (0.50, 0.78), (0.45, 0.60),
                  (0.05, 0.0), (0.53, 0.0)]]),
    "=": (0.60, [[(0.06, 0.34), (0.52, 0.34)], [(0.06, 0.60), (0.52, 0.60)]]),
    "+": (0.62, [[(0.06, 0.45), (0.54, 0.45)], [(0.30, 0.21), (0.30, 0.69)]]),
    "-": (0.56, [[(0.06, 0.45), (0.50, 0.45)]]),
    "/": (0.44, [[(0.04, -0.12), (0.40, 1.02)]]),
    "(": (0.34, [arc(0.42, 0.45, 0.30, 0.66, 118, 242)]),
    ")": (0.34, [arc(-0.08, 0.45, 0.30, 0.66, -62, 62)]),
    " ": (0.34, []),
    "d": (0.58, [arc(0.25, 0.27, 0.21, 0.27, 15, 375), [(0.47, 1.0), (0.47, 0.07), (0.53, 0.0)]]),
}
LATIN = [c for c in CHALK_GLYPHS if c.isascii() or c in "μθΣ"]
# The title's letters, added after LATIN so the old board's random words keep their draws. The slant moves a
# capital's top right by about 0.15: S is wider, the apostrophe sits back over the n; the title's word gap is
# an en space (U+2002; " " is the old board's) and its a is U+0251.
EN, ALPHA = chr(0x2002), chr(0x0251)
CHALK_GLYPHS.update({
    "e": (0.52, [[(0.06, 0.29), (0.45, 0.29), (0.44, 0.40), (0.37, 0.51), (0.25, 0.55), (0.13, 0.51), (0.05, 0.39),
                  (0.04, 0.22), (0.09, 0.08), (0.20, 0.0), (0.33, 0.0), (0.44, 0.07)]]),
    "w": (0.74, [[(0.02, 0.55), (0.18, 0.0), (0.36, 0.42), (0.54, 0.0), (0.70, 0.55)]]),
    "'": (0.14, [[(-0.06, 1.0), (-0.09, 0.80)]]),
    "S": (0.70, [[(0.54, 0.86), (0.45, 0.97), (0.31, 1.0), (0.16, 0.97), (0.07, 0.86), (0.08, 0.72), (0.18, 0.62),
                  (0.40, 0.50), (0.52, 0.38), (0.54, 0.22), (0.47, 0.08), (0.33, 0.0), (0.18, 0.0), (0.06, 0.10)]]),
    "L": (0.56, [[(0.10, 1.0), (0.10, 0.0), (0.52, 0.0)]]),
    EN: (0.62, []),
    # The title's a: the formulas' a hides its stem in the bowl's right side (the title read "Low"); this bowl is
    # narrower and the stem stands clear of it, up to the x-height, with a tail.
    ALPHA: (0.60, [arc(0.23, 0.27, 0.18, 0.27, 25, 340),
                   [(0.47, 0.56), (0.47, 0.06), (0.55, 0.0)]]),
})
OLD_EMBED, HEAVY_EMBED = 0.01, 0.04  # share of old writing pressed into the pores; heavy old lines


class ChalkHand(Hand):
    """Turns ideal polylines into chalk strokes: dict(points (n, 2) face u, v, force (n,) N, tip (n, 3)).

    The chalk's tip is worn to an elliptic face (``tip_mm`` semi-axes at the mean force), held at an angle
    that drifts from glyph to glyph; the contact grows with the press, so a stroke's width follows its
    pressure and its direction against the tip. The chalk lands heavy, its press varies along the stroke,
    bears down at sharp corners (or the hand lifts there), now and then skips on the tooth, and lifts off
    into a sparse tail of 3-10 mm."""

    overshoot, bow, head, head_deg = 0.006, 0.0015, 0.022, 25

    def __init__(self, rng, force=(1.6, 2.8), wobble_mm=0.6, tremor_mm=0.12, tip_mm=(2.4, 1.6), tip_deg=35.0):
        super().__init__(rng, wobble_mm, tremor_mm)
        self.force = force
        self.skips, self.p_split = 1 / 0.08, 0.25  # skips per m of stroke; share of sharp corners the hand lifts at
        self.tip, self.f_ref = np.asarray(tip_mm) * 1e-3, float(np.mean(force))
        self.tip_angle = math.radians(tip_deg + rng.normal(0, 12))

    def stroke(self, points, force=None):
        pts, s, t, uv = self.path(points, 0.0008)
        n, rng = len(t), self.rng
        uv = self.shake(uv, 10)
        f0 = rng.uniform(*self.force) if force is None else force
        length = t[-1]
        land = (1 + rng.uniform(0.1, 0.35) * np.exp(-t / rng.uniform(0.0015, 0.004))) * (0.7 + 0.3 * np.clip(t / 0.0006, 0, 1))
        tail = max(min(rng.uniform(0.003, 0.010), 0.3 * length), 1e-4)
        floor, x = rng.uniform(0.1, 0.3), np.clip((length - t) / tail, 0, 1)
        lift = floor + (1 - floor) * x * x * (3 - 2 * x)
        f = f0 * land * lift * np.clip(1 + 0.18 * smooth_noise(rng, n, 8), 0.5, 1.5)
        for k in np.flatnonzero(turns(pts) > math.radians(50)):  # sharp corners: the hand slows and bears down
            f *= 1 + rng.uniform(0.2, 0.45) * np.exp(-0.5 * ((t - s[k + 1]) / 0.0013) ** 2)
        for _ in range(rng.poisson(length * self.skips)):  # skips: the chalk bounces on the tooth, about one per 8 cm
            f *= 1 - rng.uniform(0.5, 0.85) * np.exp(-0.5 * ((t - rng.uniform(0.15, 0.85) * length) / rng.uniform(0.0008, 0.0025)) ** 2)
        grow = np.clip(0.55 + 0.45 * f / self.f_ref, 0.5, 1.3)  # the contact grows with the press
        angle = self.tip_angle + math.radians(4) * smooth_noise(rng, n, 30)  # the fingers roll the chalk
        return dict(points=uv, force=f, tip=np.c_[self.tip[0] * grow, self.tip[1] * grow, angle])

    def pieces(self, poly, p_split=None):
        """A glyph's polyline, split at some sharp corners (the hand lifts and sets down again)."""
        p_split = self.p_split if p_split is None else p_split
        pts = np.asarray(poly, float)
        out, start = [], 0
        for k in np.flatnonzero(turns(pts) > math.radians(70)) + 1:
            if self.rng.random() < p_split:
                out.append(pts[start:k + 1])
                start = k
        return out + [pts[start:]]

    def text(self, text, u, v, height, slant_deg=10.0):
        """Strokes of ``text`` (``_x`` subscript, ``^x`` superscript) from baseline start (u, v): the line runs
        a little up- or downhill, letters grow and shrink along it and each has its own size, width, slant,
        tilt, baseline and spacing; a glyph's strokes do not quite meet."""
        rng = self.rng
        slant0 = slant_deg + rng.normal(0, 2)
        rise = math.tan(math.radians(rng.normal(0, 1.0)))
        strokes, x, mode = [], 0.0, None
        drift, size = smooth_noise(rng, 64, 12), 1 + 0.05 * smooth_noise(rng, 64, 16)
        for ch in text:
            if ch in "_^":
                mode = ch
                continue
            scale, lift = (0.6, -0.18) if mode == "_" else (0.6, 0.55) if mode == "^" else (1.0, 0.0)
            mode = None
            advance, glyph = CHALK_GLYPHS[ch]
            at = min(int(x * 4), 63)
            g, wide = scale * size[at] * (1 + rng.normal(0, 0.07)), 1 + rng.normal(0, 0.06)
            rot = math.radians(rng.normal(0, 2.5))
            c, s_ = math.cos(rot), math.sin(rot)
            slant = math.tan(math.radians(slant0 + rng.normal(0, 3.5)))
            base = 0.07 * drift[at] + rng.normal(0, 0.025) + rise * x
            self.tip_angle += math.radians(rng.normal(0, 5))
            for poly in glyph:
                for piece in self.pieces(poly):
                    p = piece * [g * wide, g]
                    p = np.stack([p[:, 0] * c - p[:, 1] * s_, p[:, 0] * s_ + p[:, 1] * c], axis=1)
                    p += rng.normal(0, 0.018, 2) * g
                    p[:, 1] += lift + base
                    p[:, 0] += x + p[:, 1] * slant
                    strokes.append(self.stroke(np.array([u, v]) + p * height))
            x += max(advance * g * wide + rng.normal(0, 0.05), 0.5 * advance * g)
        return strokes


def incline_diagram(hand, u0=0.66, v0=0.07, base=0.44, angle_deg=30.0, block=0.075, size=0.045):
    """An incline rising to the left (vertical side at u0), a block on it, mg / N / f arrows, θ."""
    th = math.radians(angle_deg)
    height = base * math.tan(th)
    top, foot, corner = np.array([u0, v0 + height]), np.array([u0 + base, v0]), np.array([u0, v0])
    s = [hand.line(corner, foot), hand.line(corner, top), hand.line(top, foot)]
    for k in range(7):  # ground hatching
        a = corner + [0.02 + k * base / 7, 0.0]
        s.append(hand.stroke([a, a + [-0.018, -0.018]], force=1.3))
    down = (foot - top) / np.linalg.norm(foot - top)  # down the slope
    normal = np.array([-down[1], down[0]])
    if normal[1] < 0:
        normal = -normal
    at = top + down * 0.38 * np.linalg.norm(foot - top)
    corners = [at - down * block / 2, at + down * block / 2, at + down * block / 2 + normal * block,
               at - down * block / 2 + normal * block, at - down * block / 2]
    s.append(hand.stroke(corners))
    centre = at + normal * block / 2
    s += hand.arrow(centre, centre + [0.0, -0.14])
    s += hand.arrow(centre, centre + normal * 0.12)
    s += hand.arrow(at - down * block * 0.2, at - down * (block * 0.2 + 0.11))
    s += hand.text("mg", *(centre + [0.012, -0.15]), size * 0.9)
    s += hand.text("N", *(centre + normal * 0.13 + [0.01, 0.0]), size)
    s += hand.text("f", *(at - down * (block * 0.2 + 0.12) + [-0.03, 0.01]), size)
    s.append(hand.stroke(arc(*foot, 0.08, 0.08, 180 - angle_deg, 180, 12)))
    s += hand.text("θ", *(foot + [-0.13, 0.008]), size * 0.8)
    return s


def chalk_lesson(rng, text):
    """Today's lesson: ``text.title`` (text, u, v baseline start, height m, slant deg) and ``text.lines``
    [(text, u, v)] in face coordinates, and the incline diagram."""
    hand = ChalkHand(rng)
    # The title written slowly and firmly, every stroke whole (a skip broke the L, a lift parted letters).
    title, u, v, size, slant = text["title"]
    hand.skips, hand.p_split = 0.0, 0.0
    strokes = hand.text(title, u, v, size, slant_deg=slant)
    hand.skips, hand.p_split = 1 / 0.08, 0.25
    for line, u, v in text["lines"]:
        strokes += hand.text(line, u + rng.normal(0, 0.008), v + rng.normal(0, 0.004), float(text.get("height", 0.05)))
    strokes += incline_diagram(hand)
    return strokes


def random_writing(rng, grid):
    """A day's lesson nobody kept: lines of random words and a sketch or two, anywhere."""
    hand = ChalkHand(rng, force=(1.0, 2.4))
    letters = [c for c in LATIN if c != " "]
    strokes = []
    u_lo, v_hi = grid["u_min"], grid["v_max"]
    width, height = grid["cols"] * grid["res"], grid["rows"] * grid["res"]
    for _ in range(rng.integers(6, 12)):
        size = rng.uniform(0.035, 0.06)
        u, v = u_lo + rng.uniform(0.02, 0.5) * width, v_hi - rng.uniform(0.08, 0.95) * height
        words = " ".join("".join(rng.choice(letters, rng.integers(1, 6))) for _ in range(rng.integers(2, 6)))
        strokes += [dict(st, embed=OLD_EMBED) for st in hand.text(words, u, v, size)
                    if st["points"][:, 0].max() < u_lo + width - 0.01]
    for _ in range(rng.integers(0, 3)):  # a sketch: its axis drawn hard (at any angle) leaves a ghost
        c = np.array([u_lo + rng.uniform(0.2, 0.8) * width, v_hi - rng.uniform(0.3, 0.8) * height])
        r = rng.uniform(0.04, 0.12)
        strokes.append(dict(hand.stroke(arc(*c, r, r * rng.uniform(0.7, 1.2), 0, 350, 40)), embed=OLD_EMBED))
        angle = rng.uniform(0.3, 2.8)
        d = r * rng.uniform(0.9, 1.3) * np.array([math.cos(angle), math.sin(angle)])
        strokes.append(dict(hand.stroke([c - d, c + d], force=3.0), embed=HEAVY_EMBED))
    return strokes


def erase_chalk_board(L, field, grid, rng, skip=0.05, clap=None, force=(3.0, 9.0), horizontal=None, through=False):
    """One person wiping the whole board, unevenly: horizontal (mostly) or vertical bands of STEP steps, most
    of them (all with ``through``) running on past the window (the board is wider). ``clap``: the felt's
    (load, loose) at the start of every band (an eraser knocked clean)."""
    horizontal = rng.random() < 0.75 if horizontal is None else horizontal
    past = 1.0 if through else 0.7
    width, height = grid["cols"] * grid["res"], grid["rows"] * grid["res"]
    u_lo, v_hi = grid["u_min"], grid["v_max"]
    across, along = (height, width) if horizontal else (width, height)
    step = L.ERASER["felt_length"] * (1 - rng.uniform(0.15, 0.45))
    for k in range(int(across / step) + 1):
        if rng.random() < skip:  # a band nobody wiped
            continue
        if clap is not None:
            field.set_state(load=clap[0], surf=clap[1])
        start = -0.15 * along if rng.random() < past else rng.uniform(0.0, 0.15) * along
        end = 1.15 * along if rng.random() < past else along * (1 - rng.uniform(0.0, 0.2))
        for _ in range(rng.integers(1, 3)):
            n = int((end - start) / STEP)
            a = np.linspace(start, end, n)
            if rng.random() < 0.5:
                a = a[::-1]
            b = k * step + rng.normal(0, 0.01) + 0.012 * smooth_noise(rng, n, 0.3 / STEP)  # bands wander +-1-2 cm
            yaw0 = 0.0 if horizontal else math.pi / 2  # yaw 0: the long side vertical
            yaw = yaw0 + math.radians(rng.normal(0, 4)) + math.radians(5) * smooth_noise(rng, n, 0.3 / STEP)
            u, v = (u_lo + a, v_hi - b) if horizontal else (u_lo + b, v_hi - a)
            field.wipe_path(path_poses(L, u, v, yaw), felt_forces(L, rng.uniform(*force), rng.uniform(-0.5, 0.5)))


def swirl(L, field, grid, rng):
    """One curved swath (a wipe along an arc, the felt's long side across the path)."""
    width, height = grid["cols"] * grid["res"], grid["rows"] * grid["res"]
    c = np.array([grid["u_min"] + rng.uniform(0.1, 0.9) * width, grid["v_max"] - rng.uniform(0.1, 0.9) * height])
    r, a0 = rng.uniform(0.12, 0.35), rng.uniform(0, 2 * math.pi)
    sweep = rng.choice([-1, 1]) * rng.uniform(1.5, 4.5)
    n = int(abs(sweep) * r / STEP)
    a = a0 + np.linspace(0, sweep, n)
    u, v = c[0] + r * np.cos(a), c[1] + r * np.sin(a)
    heading = np.arctan2(np.gradient(v), np.gradient(u))  # yaw 0 moves the felt along +u
    field.wipe_path(path_poses(L, u, v, heading), felt_forces(L, rng.uniform(3.0, 8.0), rng.uniform(-0.5, 0.5)))


def dirty_chalk_felt(L, rng, felt_load, l_max):
    """(cells,) chalk worked into an eraser in daily use: ``felt_load`` of capacity on average, more in the
    outer strips (they lead the strokes) and unevenly along them."""
    nx, ny = L.FELT["nx"], L.FELT["ny"]
    strips = 0.7 + 0.8 * np.abs(np.linspace(-1, 1, nx)) ** 2 + 0.15 * rng.standard_normal(nx)
    pattern = np.clip(strips[:, None] * (1 + 0.06 * smooth_noise(rng, ny, 4)[None, :])
                      + 0.03 * rng.standard_normal((nx, ny)), 0.3, 2.0)
    return (l_max * felt_load * pattern / pattern.mean()).ravel().astype(np.float32)


def stained_felt(L, rng, beta=0.24):
    """(cells,) surface stain W of an eraser in daily use: whitening ``beta`` on average, about 0.18 more on
    the long edges' strips and 0.06 more toward the ends, by strips."""
    nx, ny = L.FELT["nx"], L.FELT["ny"]
    edge = np.abs(np.linspace(-1, 1, nx)) ** 3
    ends = np.abs(np.linspace(-1, 1, ny)) ** 4
    target = (beta - 0.06 + 0.18 * edge[:, None] + 0.06 * ends[None, :] + 0.05 * rng.standard_normal(nx)[:, None]
              + 0.015 * rng.standard_normal((nx, ny)))
    beta_cells = np.clip(target, 0.05, 0.9 * FELT_WHITE["beta_max"])
    return (-FELT_WHITE["l_s"] * np.log(1 - beta_cells / FELT_WHITE["beta_max"])).ravel().astype(np.float32)


# Erasers of past days: their streaks average out over many wipes into a haze (softer lines); the duty
# student's eraser, evenly loaded, leaves the even haze today's lesson is written on.
OLD_TEXTURE = dict(fine=0.06, dirt_fine=0.12, dirt=0.15, groove_depth=0.15, coarse=0.4)
OLD_K_S = 0.022  # the old board's haze: today's wipe (k_s 0.032) leaves whiter bands
DUTY_TEXTURE = dict(fine=0.03, dirt_fine=0.05, dirt=0.06, mid=0.015, groove_depth=0.08, coarse=0.2)


def chalk_board(L, text, seed=0, days=6, felt_load=0.08, clean_load=0.03, device="cuda:0"):
    """The board and eraser at the start of the wipe: dict(C, E, h of the field; load, surf, stain of the
    felt). The eraser starts ``felt_load`` of its capacity full (an eraser in daily use); the old board's last
    wipe is a thorough horizontal one with an eraser knocked clean (``clean_load``) at every band."""
    grid = L.grid()
    field = ChalkField(grid, L.board_frame()[:3], L.felt_spec(), params=dict(k_s=OLD_K_S), device=device)
    field.make_tooth()
    rng = np.random.default_rng(seed)
    l_max = field.params["l_max"]
    dirty = dirty_chalk_felt(L, rng, felt_load, l_max)
    zero = np.zeros_like(dirty)
    field.set_state(load=dirty, surf=zero)
    for day in range(days):
        field.write(random_writing(rng, grid))
        field.felt_texture(100 + day, OLD_TEXTURE)  # whichever eraser was at hand that day
        for _ in range(rng.integers(1, 3)):
            erase_chalk_board(L, field, grid, rng)
        for _ in range(rng.integers(0, 4)):
            swirl(L, field, grid, rng)
        field.set_state(load=np.maximum(field.load.numpy() * 0.6, dirty), surf=zero)  # clapped out after class
    field.felt_texture(100 + days, DUTY_TEXTURE)
    psi, field.prm.psi = field.prm.psi, 0.1  # a light, even wipe leaves faint band edges, not ruled lines
    erase_chalk_board(L, field, grid, rng, skip=0.0, clap=(dirty * clean_load / felt_load, zero), force=(6.0, 9.0),
                      horizontal=True, through=True)
    field.prm.psi = psi
    field.felt_texture(0)
    field.write(chalk_lesson(rng, text))
    return dict(C=field.C.numpy(), E=field.E.numpy(), h=field.h.numpy(), load=dirty, surf=zero, stain=stained_felt(L, rng))
