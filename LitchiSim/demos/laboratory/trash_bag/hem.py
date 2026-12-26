"""Route B: the hem's path family (the drawstring channel), its gather state per frame from the arms' plan by
drawstring length conservation, and per-particle hem targets.

State lambda in [0, 2]:
- [0, 1] slide: the hem ring, still a circle round the bin axis, slides up the outer wall and over the rim
  bead, and the band flips (the film above the string line goes from hanging down to standing up);
- [1, 2] gather: the two corners (the side seams) are drawn to the middle, each face's path becomes a lens
  arc between the corners and shrinks to A_END, and the notch region is pulled towards the hand.

Per face the path runs corner (u = 0) -> notch -> corner (u = 1). Face L's u = 0 is the -Y corner, face R's
the +Y corner, as the film coordinate s (face L s in [0, W], face R s in [W, 2W]).
Conservation per face: H(lambda) + |P - lip A| + |P - lip B| = L0, H the string inside the hem, P the pinch point.
The film's drawstring line is pinned to the path every few centimetres; the rest of the hem band follows through
weak springs to its targets.
"""

import math

import numpy as np

from .shot import BAG_W, BIN_C, H_STR, HEM_FROM, NECK_Z, STRING_L0, mj

AXIS = np.array(BIN_C[:2])                     # the hem ring's centre (x, y)
R_START = 0.1515                               # placed hem centre line at the notch (folded over, outside the bead)
# (q, r, z) spine the hem ring follows (bead top z 1.320, outer r 0.150); r never grows, so the string
# cannot go back into the hem
SLIDE = [(0.0, 0.1515, 1.2525), (0.30, 0.1515, 1.2860), (0.55, 0.1513, 1.3180), (0.78, 0.1465, 1.3300),
         (1.0, 0.1400, 1.3350)]
Y_F = 0.010                                    # final corner half gap
A_END = 0.050                                  # final face path length (corner -> corner)
BUMP = 0.020                                   # notch pulled towards the hand at full gather
NU = 241                                       # samples along a face path


def _catmull(pts, q):
    """Catmull-Rom through pts (uniform in index), at parameter q of the (monotone) q column."""
    qs = [p[0] for p in pts]
    q = min(max(q, 0.0), 1.0)
    i = max(0, min(len(qs) - 2, np.searchsorted(qs, q) - 1))
    t = (q - qs[i]) / (qs[i + 1] - qs[i])
    P = [np.array(p[1:]) for p in pts]
    p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, len(P) - 1)]
    if i == 0:
        p0 = 2 * p1 - p2
    if i + 2 > len(P) - 1:
        p3 = 2 * p2 - p1
    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def lens(y, x):
    x0 = (x * x - y * y) / (2 * x)
    rho = x - x0
    phi = math.atan2(y, -x0)
    return x0, rho, phi, 2 * rho * phi


def solve_x(y, length):
    lo, hi = 1e-6, length
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if lens(y, mid)[3] < length:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def params(lam, lift, gaps):
    """The path at state lam: dict(y_c, arc, z_c, z_n, bump, gap, U_phi, fade, g). gaps: lip gap open, cinched."""
    lam = min(max(lam, 0.0), 2.0)
    gap0, gap1 = gaps
    if lam <= 1.0:
        r, z = _catmull(SLIDE, lam)
        r = min(r, R_START)
        phi = math.pi * smoothstep((lam - 0.45) / 0.5)  # the band flips while crossing the bead
        return dict(y_c=r, arc=math.pi * r, z_c=z + lift, z_n=z + lift, bump=0.0, gap=gap0, U_phi=phi,
                    fade=smoothstep(lam / 0.6), g=0.0)
    g = lam - 1.0
    r1, z1 = _catmull(SLIDE, 1.0)
    y_c = r1 * (1 - g) ** 1.6 + Y_F * g
    arc = math.pi * r1 * (1 - g) + A_END * g
    zc = z1 + (NECK_Z - z1) * smoothstep(g)
    return dict(y_c=y_c, arc=arc, z_c=zc + lift, z_n=zc + lift + 0.006 * g, bump=BUMP * smoothstep(g),
                gap=gap0 + (gap1 - gap0) * g, U_phi=math.pi, fade=1.0, g=g)


def face_curve(side, pr, hand=None, n=NU):
    """Points (n, 3) of face side ('L' / 'R') from u = 0 to u = 1; hand: the pinch point the notch bumps to."""
    sg = -1.0 if side == "L" else 1.0
    x0, rho, phi, _ = lens(pr["y_c"], solve_x(pr["y_c"], pr["arc"]))
    u = np.linspace(0.0, 1.0, n)
    a = -phi + 2 * phi * u
    px = x0 + rho * np.cos(a)
    py = rho * np.sin(a)
    if side == "R":
        py = -py  # face R: u = 0 at +Y
    P = np.stack([AXIS[0] + sg * px, AXIS[1] + py, np.full(n, pr["z_c"])], 1)
    P[:, 2] += (pr["z_n"] - pr["z_c"]) * np.sin(np.pi * u)
    if pr["bump"] > 0 and hand is not None:
        d = np.asarray(hand) - P[n // 2]
        d /= np.linalg.norm(d)
        P += pr["bump"] * np.exp(-((u - 0.5) / 0.16) ** 2)[:, None] * d[None, :]
    return P


def arclen(P):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def at_length(P, cum, s):
    """Points at arc lengths s (array) along the polyline P."""
    s = np.clip(s, 0, cum[-1])
    i = np.clip(np.searchsorted(cum, s) - 1, 0, len(cum) - 2)
    t = (s - cum[i]) / np.maximum(cum[i + 1] - cum[i], 1e-12)
    return P[i] + (P[i + 1] - P[i]) * t[:, None]


def state_geom(side, lam, hand, lift, gaps):
    pr = params(lam, lift, gaps)
    P = face_curve(side, pr, hand)
    cum = arclen(P)
    mid = cum[-1] / 2
    A, B = at_length(P, cum, np.array([mid - pr["gap"] / 2, mid + pr["gap"] / 2]))
    return dict(pr=pr, P=P, cum=cum, lipA=A, lipB=B, H=cum[-1] - pr["gap"])


def legs(geom, hand):
    hand = np.asarray(hand)
    return np.linalg.norm(hand - geom["lipA"]) + np.linalg.norm(hand - geom["lipB"])


def solve_lambda(side, hand, lift, gaps, lo):
    """Smallest lam in [lo, 2] with H + legs <= STRING_L0 (taut, no stretch); 2 if the string must stretch."""
    def F(lam):
        g = state_geom(side, lam, hand, lift, gaps)
        return g["H"] + legs(g, hand) - STRING_L0

    hi = 2.0
    if F(lo) <= 0:
        return lo
    if F(hi) > 0:
        return hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if F(mid) > 0:
            lo = mid
        else:
            hi = mid
    return hi


class RouteB:
    """The arms' plan (``frames``, ``sides.{L,R}.pinch`` per frame, ``args``) and the hem timing it sets."""

    def __init__(self, plan):
        self.plan = plan
        a = plan["args"]
        self.gaps = (float(a["lip_gap0"]), float(a["lip_gap1"]))  # lip-to-lip path length, open -> cinched
        self.lip_half = float(a["lip_gap0"]) / 2  # the film's hard-pinned lips sit at the open gap
        self.lam_smooth = float(a["lam_smooth"])
        self.lift = float(a["lift"])
        self.lift_frames = (float(a["lift_f0"]) + 2.0, float(a["lift_f1"]))
        self.contents_frames = (float(a["contents_f0"]), float(a["contents_f1"]))

    def lift_at(self, f):
        if "loop_lift" in self.plan:
            return self.plan["loop_lift"][int(f) - 1]
        f0, f1 = self.lift_frames
        return self.lift * mj((f - f0) / (f1 - f0))

    def pinch(self, side, f):
        i = min(max(int(round(f)) - 1, 0), len(self.plan["frames"]) - 1)
        return np.array(self.plan["sides"][side]["pinch"][i])

    def geometry(self, side, lam, hand, lift):
        return state_geom(side, lam, hand, lift, self.gaps)

    def endpoint(self, side, frame, grab):
        # Dynamic loops are free even while the hands approach.
        sample = frame if "loop_lift" in self.plan else max(frame, grab)
        return self.pinch(side, sample)

    def legs(self, side, frame, grab, state):
        """The two visible segments of each loop share one fingertip pinch."""
        pinch = self.endpoint(side, frame, grab)
        hem = self.geometry(side, state["lam"], pinch, state["lift"])
        return ((hem["lipA"], pinch), (hem["lipB"], pinch))

    def solve_states(self, frames, grab):
        """frame -> dict(lam, lift); lam never decreases; the loop is free before grab."""
        out, lam_prev = {}, 0.0
        for f in frames:
            st = dict(lift=self.lift_at(f))
            lam = 0.0
            if f >= grab:
                ls = [solve_lambda(s, self.pinch(s, f), st["lift"], self.gaps, lam_prev) for s in "LR"]
                lam = max(lam_prev, 0.5 * (ls[0] + ls[1]))
            lam_prev = st["lam"] = lam
            out[f] = st
        if self.lam_smooth > 0:
            # round the corner where lambda reaches 2 (else the hem stops dead in one frame): zero-phase Gaussian
            fs = sorted(out)
            lam = np.array([out[f]["lam"] for f in fs])
            r = int(np.ceil(3 * self.lam_smooth))
            k = np.arange(-r, r + 1)
            ker = np.exp(-0.5 * (k / self.lam_smooth) ** 2)
            ker /= ker.sum()
            pad = np.concatenate([lam[:1].repeat(r), lam, lam[-1:].repeat(r)])
            lam_s = np.array([float((ker * pad[i:i + len(k)]).sum()) for i in range(len(lam))])
            lam_s = np.maximum.accumulate(np.minimum(lam_s, 2.0))
            for f, value in zip(fs, lam_s, strict=True):
                if f >= grab:
                    out[f]["lam"] = float(value)
        return out


class BagHem:
    """Pin targets for the film's hem particles (h above HEM_FROM): film coordinates s (around), h (up), the
    placed positions (in the bin's frame) and that frame's origin in the world."""

    def __init__(self, route, s, h, placed, origin):
        self.route = route
        self.s, self.h = np.asarray(s), np.asarray(h)
        self.hem = self.h > HEM_FROM - 1e-6
        self.X0, self.origin = np.asarray(placed), np.asarray(origin)
        W = BAG_W
        self.face = np.where(self.s <= W + 1e-9, 0, 1)  # seams (s = 0, W, 2W) handled below
        self.sf = np.where(self.face == 0, self.s, self.s - W)
        hrows, count = np.unique(np.round(self.h[self.hem], 5), return_counts=True)
        hrows = hrows[count >= 50]  # full rows only
        self.h_c = float(hrows[np.argmin(np.abs(hrows - H_STR))])
        self.idx = np.flatnonzero(self.hem)

    def pin_weights(self, spacing, weak=0.15):
        """1 for hard pins (the centre line every ~spacing of film, the seams, the two lips per face), weak
        for the other hem particles."""
        w = np.zeros(len(self.s))
        w[self.idx] = weak
        line = np.flatnonzero(self.hem & (np.abs(self.h - self.h_c) < 2e-5))
        W, hard = BAG_W, set()
        for face in (0, 1):
            vf = line[self.face[line] == face]
            sf = self.sf[vf]
            for k in np.arange(0.0, W + 1e-9, spacing):
                j = np.argmin(np.abs(sf - k))
                if abs(sf[j] - k) < spacing * 0.3:
                    hard.add(int(vf[j]))
            left, right = vf[sf < W / 2], vf[sf > W / 2]  # the lips: centre-line particles next to the notch
            hard.add(int(left[np.argmax(self.sf[left])]))
            hard.add(int(right[np.argmin(self.sf[right])]))
            for e in (0.0, W):
                hard.add(int(vf[np.argmin(np.abs(sf - e))]))
        w[sorted(hard)] = 1.0
        return w

    def _face_targets(self, side, lam, hand, lift, sel):
        g = self.route.geometry(side, lam, hand, lift)
        P, cum, pr = g["P"], g["cum"], g["pr"]
        W = BAG_W
        sA, sB = W / 2 - self.route.lip_half, W / 2 + self.route.lip_half
        mid = cum[-1] / 2
        lA, lB = mid - pr["gap"] / 2, mid + pr["gap"] / 2
        sf = self.sf[sel]
        sf = np.where(self.s[sel] >= (2 * W if side == "R" else W) - 1e-9, W, sf)  # the far seam is u = 1
        ell = np.where(sf <= sA, sf / sA * lA,
                       np.where(sf >= sB, lB + (sf - sB) / (W - sB) * (cum[-1] - lB),
                                lA + (sf - sA) / (sB - sA) * (lB - lA)))
        C = at_length(P, cum, ell)
        rad = C[:, :2] - AXIS[None, :]
        rad = rad / np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-9)
        U = np.zeros_like(C)
        U[:, :2] = math.sin(pr["U_phi"]) * rad
        U[:, 2] = -math.cos(pr["U_phi"])
        return C, U

    def targets(self, lam, hands, lift):
        """Positions in the bin's frame for every particle (the hem on the path; the rest as placed)."""
        T = self.X0.copy()
        for side, face in (("L", 0), ("R", 1)):
            sel = self.idx[self.face[self.idx] == face]
            C, U = self._face_targets(side, lam, hands[side], lift, sel)
            T[sel] = C + (self.h[sel] - self.h_c)[:, None] * U - self.origin[None, :]
        return T
