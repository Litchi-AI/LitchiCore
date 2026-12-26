"""The wipe: force control by servo stiffness on the PD gripper, and a person's wiping plan.

The plan is minimum-jerk tracks in face coordinates: u, v (the eraser centre), the depth (palm target past
touching; negative: a gap) and the yaw about the board normal. A press of F is the depth F / k_normal + F / k_felt
on the soft normal slide, which takes no velocity target (in contact it would only add damping), and every press
and lift passes through touching at rest, so the felt lands and leaves without an impact. The wipe is a person's
(``ROUGH``, seeded): ``bands`` (chalk) steps down, a stroke each way per band; ``block`` (marker) takes one block of
the notes off in four bands. Both hook into each end, scrub there, turn the felt as it stops, tremble, and tilt
the palm a little (the felt bed is 0.6 mm deep: 0.2 deg moves a third of the load). The pressure the field sees is
the physics' answer to them.
"""

import bisect
import math

import numpy as np

K_NORMAL, K_FELT = 1263.0, 8000.0  # N/m: the 4 Hz z slide moving 2 kg; the felt bed


class Track:
    """Piecewise minimum-jerk interpolation of keys [(t, value)], held after the last."""

    def __init__(self):
        self.keys, self.times = [], []

    def add(self, t, value):
        if self.keys and t < self.keys[-1][0]:
            raise ValueError("Track keys must be in time order")
        self.keys.append((float(t), float(value)))
        self.times.append(float(t))
        return self

    def hold(self, t):
        return self.add(t, self.keys[-1][1])

    def last(self):
        return self.keys[-1][1]

    def at(self, t):
        """(value, rate) at time t."""
        keys = self.keys
        if t <= keys[0][0]:
            return keys[0][1], 0.0
        k = bisect.bisect_left(self.times, t)  # first key at or after t
        if k >= len(keys):
            return keys[-1][1], 0.0
        (t0, a), (t1, b) = keys[k - 1], keys[k]
        if t1 <= t0:
            return b, 0.0
        s = (t - t0) / (t1 - t0)
        shape = s**3 * (10 - 15 * s + 6 * s * s)
        rate = 30 * s * s * (1 - s) ** 2 / (t1 - t0)
        return a + (b - a) * shape, (b - a) * rate


class Plan:
    """u, v, depth and yaw tracks plus half-sine swings [(t0, t1, amplitude)] of the yaw (rad) and arcs of
    the path across the stroke (m) during strokes; a hook track (m across the strokes), tilt tracks (rad
    about the palm's x and y) and tremors [(t0, t1, m, hz, hz, phase, phase, rad, hz, phase)] under
    half-sine envelopes."""

    def __init__(self, k_normal=K_NORMAL, k_felt=K_FELT):
        self.u, self.v, self.depth, self.yaw = Track(), Track(), Track(), Track()
        self.tracks = (self.u, self.v, self.depth, self.yaw)
        self.hook, self.tilt_x, self.tilt_y = Track().add(0, 0.0), Track().add(0, 0.0), Track().add(0, 0.0)
        self.k_normal, self.k_felt = float(k_normal), float(k_felt)
        self.swings, self.arcs, self.tremors = [], [], []
        self.labels = []  # [(t, name)] phase starts

    def press(self, force):
        return force / self.k_normal + force / self.k_felt

    def now(self):
        return max(track.keys[-1][0] for track in self.tracks)

    def hold(self, t, *tracks):
        for track in tracks or self.tracks:
            track.hold(t)

    def start(self):
        """(u, v, yaw, felt height off the board) of the eraser at t = 0."""
        return self.u.keys[0][1], self.v.keys[0][1], self.yaw.keys[0][1], -self.depth.keys[0][1]

    def sample(self, t):
        (u, du), (v, dv), (d, dd), (yaw, dyaw) = (track.at(t) for track in self.tracks)
        bow = dbow = 0.0
        for t0, t1, amp in self.swings:
            if t0 <= t <= t1:
                s = (t - t0) / (t1 - t0)
                yaw, dyaw = yaw + amp * math.sin(math.pi * s), dyaw + amp * math.pi * math.cos(math.pi * s) / (t1 - t0)
        for t0, t1, amp, wobble, phase, n in self.arcs:  # sin(pi s) (amp + wobble sin(2 pi n s + phase))
            if t0 <= t <= t1:
                s = (t - t0) / (t1 - t0)
                env, denv = math.sin(math.pi * s), math.pi * math.cos(math.pi * s)
                inner = amp + wobble * math.sin(2 * math.pi * n * s + phase)
                dinner = wobble * 2 * math.pi * n * math.cos(2 * math.pi * n * s + phase)
                bow, dbow = bow + env * inner, dbow + (denv * inner + env * dinner) / (t1 - t0)
        hook, dhook = self.hook.at(t)
        bow, dbow = bow + hook, dbow + dhook
        for t0, t1, amp, f1, f2, p1, p2, yamp, f3, p3 in self.tremors:  # sin(pi s) (two sines; one of the yaw)
            if t0 <= t <= t1:
                s = (t - t0) / (t1 - t0)
                env, denv = math.sin(math.pi * s), math.pi * math.cos(math.pi * s) / (t1 - t0)
                w1, w2, w3 = (2 * math.pi * f for f in (f1, f2, f3))
                x = amp * (math.sin(w1 * (t - t0) + p1) + 0.6 * math.sin(w2 * (t - t0) + p2))
                dx = amp * (w1 * math.cos(w1 * (t - t0) + p1) + 0.6 * w2 * math.cos(w2 * (t - t0) + p2))
                bow, dbow = bow + env * x, dbow + denv * x + env * dx
                y, dy = yamp * math.sin(w3 * (t - t0) + p3), yamp * w3 * math.cos(w3 * (t - t0) + p3)
                yaw, dyaw = yaw + env * y, dyaw + denv * y + env * dy
        return u, du, v + bow, dv + dbow, d, dd, yaw, dyaw

    def tilt(self, t):
        """(tilt about the palm's x, its rate, tilt about y, its rate) at time t, rad."""
        return (*self.tilt_x.at(t), *self.tilt_y.at(t))

    def label(self, t):
        return self.labels[max([k for k, (t0, _) in enumerate(self.labels) if t0 <= t] or [0])][1]

    def touch_and_press(self, t, press, touch_s, press_s):
        """Depth from where it is to 0 (touching, at rest) over touch_s, then to ``press``."""
        self.depth.add(t + touch_s, 0.0).add(t + touch_s + press_s, press)
        return t + touch_s + press_s


# A person's wipe, seeded. Per band (each value once, in a random order, +- spread_mm) the ends stagger by
# centimetres: bands' start, turn and return (mm from u0, u0 - length and the start); block's run past the block's
# ends (over_mm). Block's palm tilts are smaller: at 0.18 deg a felt end pressed 1.6-1.8 times the mean.
ROUGH = {
    "bands": dict(seed=11, start_mm=(-110.0, -55.0, 0.0), left_mm=(-20.0, 40.0, 100.0), back_mm=(-130.0, -75.0, -25.0),
                  spread_mm=12.0, band_mm=8.0, slope_deg=2.2, arc_mm=(35.0, 60.0), wave_mm=5.0, waves=(1.0, 2.0),
                  hook_mm=(6.0, 18.0), end_yaw_deg=(8.0, 14.0), end_s=0.22, turn_yaw_deg=(4.0, 10.0), band_yaw_deg=2.5,
                  yaw_max_deg=15.0, swing=(0.6, 1.0), tilt_deg=0.18, tilt_s=0.35, turn_tilt_deg=(0.2, 0.4),
                  cross_tilt_deg=0.25, tremor_mm=0.6, tremor_hz=(3.1, 4.7), tremor_yaw_deg=0.6, scrub_two=0.4,
                  scrub_mm=(25.0, 50.0), scrub_short_mm=(-10.0, 20.0), scrub_v_mm=12.0, scrub_yaw_deg=(10.0, 20.0),
                  scrub_s=0.22),
    "block": dict(seed=11, over_mm=(5.0, 30.0, 55.0, 80.0), top_mm=18.0, spread_mm=10.0, band_mm=3.0, slope_deg=0.8,
                  arc_mm=(10.0, 20.0), wave_mm=4.0, waves=(1.0, 2.0), hook_mm=(4.0, 10.0), end_yaw_deg=(12.0, 22.0),
                  end_s=0.22, band_yaw_deg=2.5, yaw_max_deg=20.0, swing=(0.6, 1.0), tilt_deg=0.07, tilt_s=0.35,
                  turn_tilt_deg=(0.1, 0.2), cross_tilt_deg=0.25, tremor_mm=0.6, tremor_hz=(3.1, 4.7),
                  tremor_yaw_deg=0.6, scrub_two=0.4, scrub_mm=(25.0, 50.0), scrub_short_mm=(-10.0, 15.0),
                  scrub_v_mm=10.0, scrub_yaw_deg=(10.0, 20.0), scrub_s=0.22),
}


def rough_plan(L, kind, k_normal=K_NORMAL, k_felt=K_FELT, rough=None, **options):
    """The configured person's wipe (``kind`` bands or block, ``rough`` over ROUGH[kind])."""
    r = dict(ROUGH[kind], **(rough or {}))
    builder = {"bands": _bands, "block": _block}[kind]
    return builder(L, r, Plan(k_normal, k_felt), **options)


def _tilts(p, r, rng, stops, turns, t_off, t):
    """A random walk of the press along (x) and across (y) the felt while it wipes; as each stroke stops
    and at each turn one end of the felt eases off (x); none while it lands, lifts or moves between bands."""
    deg = math.radians
    pm = lambda: float(rng.choice([-1.0, 1.0]))  # noqa: E731
    t_on = next(t0 for t0, name in p.labels if name.startswith("band"))
    special = [(s - 0.08, "turn") for s in stops] + [((a + b) / 2, "turn") for a, b in turns]
    keys, tk = [], t_on
    while tk < t_off:
        if not any(abs(tk - s) < 0.2 for s, _ in special):
            keys.append((tk, None))
        tk += r["tilt_s"] * rng.uniform(0.7, 1.3)
    keys += special
    for tk, kind in sorted(keys):
        tx = ty = 0.0
        if kind == "turn":
            tx, ty = pm() * rng.uniform(*r["turn_tilt_deg"]), rng.normal(0, r["cross_tilt_deg"])
        elif "stroke" in p.label(tk):
            tx = float(np.clip(rng.normal(0, r["tilt_deg"]), -2 * r["tilt_deg"], 2 * r["tilt_deg"]))
            ty = float(np.clip(rng.normal(0, r["cross_tilt_deg"]), -2 * r["cross_tilt_deg"], 2 * r["cross_tilt_deg"]))
        p.tilt_x.add(tk, deg(tx))
        p.tilt_y.add(tk, deg(ty))
    p.tilt_x.add(t_off, 0.0).hold(t)
    p.tilt_y.add(t_off, 0.0).hold(t)


class _Person:
    """One person's moves, written into a plan in the order its random draws are made (that order is the plan)."""

    def __init__(self, L, r, p, force, turn_force, overlap, swing_deg, lift_mm, gap_mm):
        deg = math.radians
        self.L, self.r, self.p, self.rng = L, r, p, np.random.default_rng(r["seed"])
        self.hw, self.hl = hw, hl = L.ERASER["felt_width"] / 2, L.ERASER["felt_length"] / 2
        self.ymax = ymax = deg(r["yaw_max_deg"])
        (ua, ub), (va, vb) = L.WIPE_AREA["u"], L.WIPE_AREA["v"]
        c, s = math.cos(ymax), math.sin(ymax)
        # The felt centre's range that keeps the felt inside WIPE_AREA at any yaw up to yaw_max_deg.
        self.u_lo, self.u_hi = ua + hw * c + hl * s, ub - hw * c - hl * s
        self.v_lo, self.v_hi = va + hl * c + hw * s, vb - hl * c - hw * s
        self.step = L.ERASER["felt_length"] * (1 - overlap)
        self.swing = deg(swing_deg)
        self.base_max = ymax - (deg(swing_deg) + deg(r["tremor_yaw_deg"]))  # the yaw a band holds between swings
        self.press, self.ease = p.press(force), p.press(turn_force * force)
        self.lifted, self.gap = -lift_mm * 1e-3, -gap_mm * 1e-3
        self.yaw, self.sign, self.stops, self.turns = 0.0, 1.0, [], []

    def clip_u(self, x):
        return float(min(max(x, self.u_lo), self.u_hi))

    def clip_v(self, x):
        return float(min(max(x, self.v_lo), self.v_hi))

    def pm(self):
        return float(self.rng.choice([-1.0, 1.0]))

    def away(self):
        """A turn toward the other side."""
        return -math.copysign(1.0, self.yaw) if abs(self.yaw) > math.radians(1.0) else self.pm()

    def stagger(self, key, n):
        """Each of r[key] (mm) once per band in a random order, +- spread_mm, in m."""
        return (self.rng.permutation(np.resize(self.r[key], n)) + self.rng.uniform(-1, 1, n) * self.r["spread_mm"]) * 1e-3

    def slopes(self, n, sigma_deg):
        deg, rng = math.radians, self.rng
        return rng.permutation(np.resize([-1.0, 0.3, 1.0], n)) * deg(self.r["slope_deg"]) + rng.normal(0, deg(sigma_deg), n)

    def band_offset(self):
        """A band's v off its place, m."""
        b = self.r["band_mm"]
        return float(np.clip(self.rng.normal(0, b), -2 * b, 2 * b)) * 1e-3

    def band_yaw(self):
        return float(np.clip(self.rng.normal(0, math.radians(self.r["band_yaw_deg"])), -self.base_max, self.base_max))

    def land(self, u, v, hold_s, approach_s, touch_s):
        """Hold lifted over (u, v), approach to gap_mm off the board, touch and press."""
        p = self.p
        p.u.add(0, u)
        p.v.add(0, v)
        p.yaw.add(0, self.yaw)
        p.depth.add(0, self.lifted)
        p.labels.append((0.0, "hold"))
        t = hold_s
        p.hold(t)
        p.labels.append((t, "approach"))
        p.depth.add(t + approach_s, self.gap)
        t = p.touch_and_press(t + approach_s, self.press, touch_s, touch_s)
        p.hold(t, p.u, p.v, p.yaw)
        return t

    def stroke(self, t, T, end, v_end, either_way):
        """A stroke of T s to (end, v_end) bowing either way (bands) or always one way (block: one arm, so the
        bands' overlap does not open); returns its end time and hook."""
        p, r, rng, deg, mm = self.p, self.r, self.rng, math.radians, 1e-3
        mid, wave = 0.5 * (p.v.last() + v_end), r["wave_mm"] * mm
        arc = rng.uniform(*r["arc_mm"]) * mm
        arc = float(np.clip(arc * self.pm() if either_way else arc, self.v_lo - mid + wave, self.v_hi - mid - wave))
        hook = float(np.clip(rng.uniform(*r["hook_mm"]) * mm * self.pm(), self.v_lo - v_end, self.v_hi - v_end))
        # The last turn's hook relaxes early in the stroke; this one bends in over its last 30%, and the
        # wrist pivots the felt as it slows (end_s of the stroke): one end of the leading edge stops
        # first, so the pile settles in a wedge, not along a straight edge.
        p.hook.add(t + 0.4 * T, 0.0).add(t + 0.7 * T, 0.0).add(t + T, hook)
        yaw_end = self.yaw + self.away() * deg(rng.uniform(*r["end_yaw_deg"]))
        yaw_end = float(np.clip(yaw_end, -self.base_max, self.base_max))
        p.yaw.add(t + (1 - r["end_s"]) * T, self.yaw).add(t + T, yaw_end)
        self.yaw = yaw_end
        t += T
        self.stops.append(t)
        p.u.add(t, end)
        p.v.add(t, v_end)
        p.hold(t, p.depth, p.yaw)
        p.swings.append((t - T, t, self.sign * self.swing * rng.uniform(*r["swing"])))
        p.arcs.append((t - T, t, arc, r["wave_mm"] * mm, rng.uniform(0, 2 * math.pi), rng.uniform(*r["waves"])))
        f1, f2 = (f * rng.uniform(0.9, 1.1) for f in r["tremor_hz"])
        p.tremors.append((t - T, t, r["tremor_mm"] * mm, f1, f2, *rng.uniform(0, 2 * math.pi, 2),
                          deg(r["tremor_yaw_deg"]), rng.uniform(2.0, 3.0), rng.uniform(0, 2 * math.pi)))
        self.sign = -self.sign
        return t, hook

    def scrubs(self, t, end, v_end, hook, direction, label):
        """Before turning or leaving the band a person scrubs the end: 1-2 short strokes back in and out again,
        each stopping somewhere else with the felt turned the other way (up to yaw_max: no swing here), so what
        the felt drops lies in a fan of clumps, not along its long edge."""
        p, r, rng, deg, mm = self.p, self.r, self.rng, math.radians, 1e-3
        for j in range(1 + int(rng.random() < r["scrub_two"])):
            for leg, reach in (("in", r["scrub_mm"]), ("out", r["scrub_short_mm"])):
                p.labels.append((t, f"{label}{j}{leg}"))
                t += r["scrub_s"] * rng.uniform(0.85, 1.15)
                yaw = self.yaw + self.away() * deg(rng.uniform(*r["scrub_yaw_deg"]))
                self.yaw = float(np.clip(yaw, -self.ymax, self.ymax))
                p.u.add(t, self.clip_u(end - direction * rng.uniform(*reach) * mm))
                v = v_end + rng.uniform(-1, 1) * r["scrub_v_mm"] * mm
                p.v.add(t, float(np.clip(v, self.v_lo - hook, self.v_hi - hook)))
                p.yaw.add(t, self.yaw)
                p.hold(t, p.depth)
                p.hook.hold(t)
                self.stops.append(t)
        return t

    def shift(self, t, shift_s, u, v, label):
        """Ease, leave through touching, lift gap_mm, move to (u, v), land, press again. The lifted move takes 0.28
        of the shift; a long one takes longer (an arm's peak is about 0.6 m/s)."""
        p = self.p
        p.labels.append((t, label))
        move = math.hypot(u - p.u.last(), v - p.v.last() - p.hook.last())
        T = shift_s * max(1.0, move / 0.12)
        p.depth.add(t + 0.12 * T, self.ease).add(t + 0.25 * T, 0.0).add(t + 0.4 * T, self.gap).hold(t + 0.7 * T)
        p.depth.add(t + 0.8 * T, 0.0).add(t + T, self.press)
        self.yaw = self.band_yaw()
        for track, value in ((p.v, v), (p.u, u), (p.yaw, self.yaw), (p.hook, 0.0)):
            track.hold(t + 0.42 * T).add(t + 0.7 * T, value).hold(t + T)
        return t + T

    def retreat(self, t, retreat_s):
        """Lift off, add the palm's tilts and check the felt stays inside WIPE_AREA."""
        p, L = self.p, self.L
        p.labels.append((t, "retreat"))
        p.depth.add(t + 0.3 * retreat_s, 0.0).add(t + retreat_s, self.lifted)
        t_off = t
        t += retreat_s
        p.hold(t, p.u, p.v, p.yaw)
        p.hook.hold(t)
        _tilts(p, self.r, self.rng, self.stops, self.turns, t_off, t)
        bounds, slack = felt_bounds(L, p), 0.003
        (ua, ub), (va, vb) = L.WIPE_AREA["u"], L.WIPE_AREA["v"]
        if bounds[0] < ua - slack or bounds[1] > ub + slack or bounds[2] < va - slack or bounds[3] > vb + slack:
            raise ValueError(f"rough_plan: the felt leaves the wiping area {L.WIPE_AREA}: u, v range {bounds}")
        return p


def _bands(L, r, p, u0, v0, length, bands, force, turn_force, stroke_s, turn_s, shift_s, hold_s, approach_s, touch_s,
           retreat_s, overlap=0.3, swing_deg=7.0, lift_mm=12.0, gap_mm=2.0):
    """Horizontal bands (yaw about 0, the long side vertical) stepping down from v0, each a stroke to the left
    and one back with a turn between; a stroke of length d takes stroke_s sqrt(d / length)."""
    h = _Person(L, r, p, force, turn_force, overlap, swing_deg, lift_mm, gap_mm)
    starts, lefts, backs = h.stagger("start_mm", bands), h.stagger("left_mm", bands), h.stagger("back_mm", bands)
    slopes = h.slopes(bands, 0.4)
    us = [h.clip_u(u0 + s) for s in starts]
    vs = [v0 - k * h.step + h.band_offset() for k in range(bands)]
    h.yaw = h.band_yaw()
    t = h.land(us[0], h.clip_v(vs[0]), hold_s, approach_s, touch_s)
    for band in range(bands):
        ends = [h.clip_u(us[band] - length + lefts[band]), h.clip_u(us[band] + backs[band])]
        for k, end in enumerate(ends):
            p.labels.append((t, f"band{band}_stroke{k}"))
            T = stroke_s * math.sqrt(max(abs(end - p.u.last()), 0.1) / length)
            v_end = h.clip_v(vs[band] + math.tan(slopes[band]) * (end - us[band]))
            t, hook = h.stroke(t, T, end, v_end, either_way=True)
            t = h.scrubs(t, end, v_end, hook, -1.0 if k == 0 else 1.0, f"band{band}_scrub{k}")
            if k == 0:  # turn: ease off and press again while the wrist turns the felt
                p.labels.append((t, f"band{band}_turn0"))
                h.turns.append((t, t + turn_s))
                p.depth.add(t + turn_s / 2, h.ease).add(t + turn_s, h.press)
                yaw = h.yaw + h.away() * math.radians(h.rng.uniform(*r["turn_yaw_deg"]))
                h.yaw = float(np.clip(yaw, -h.base_max, h.base_max))
                p.yaw.add(t + turn_s, h.yaw)
                t += turn_s
                p.hold(t, p.u, p.v, p.yaw)
                p.hook.hold(t)
        if band < bands - 1:
            t = h.shift(t, shift_s, us[band + 1], h.clip_v(vs[band + 1]), f"shift{band}")
    return h.retreat(t, retreat_s)


def _block(L, r, p, bands, force, turn_force, stroke_s, shift_s, hold_s, approach_s, touch_s, retreat_s, overlap=0.3,
           swing_deg=7.0, lift_mm=12.0, gap_mm=2.0):
    """Horizontal bands (yaw about 0, the long side vertical) stepping down over ERASE_BLOCK, one stroke each,
    the first to the left from the block's right and the next back, the top band top_mm over the block; a
    stroke of length d takes stroke_s sqrt(d / 0.6 m)."""
    h = _Person(L, r, p, force, turn_force, overlap, swing_deg, lift_mm, gap_mm)
    (ba, bb), (_, bv1) = L.ERASE_BLOCK["u"], L.ERASE_BLOCK["v"]
    lefts = [h.clip_u(ba - h.hw - x) for x in h.stagger("over_mm", bands)]
    rights = [h.clip_u(bb + h.hw + x) for x in h.stagger("over_mm", bands)]
    starts = [rights[k] if k % 2 == 0 else lefts[k] for k in range(bands)]
    ends = [lefts[k] if k % 2 == 0 else rights[k] for k in range(bands)]
    slopes = h.slopes(bands, 0.2)
    top = bv1 + r["top_mm"] * 1e-3 - h.hl
    vs = [h.clip_v(top - k * h.step + h.band_offset()) for k in range(bands)]
    h.yaw = h.band_yaw()
    t = h.land(starts[0], vs[0], hold_s, approach_s, touch_s)
    for band in range(bands):
        end = ends[band]
        p.labels.append((t, f"band{band}_stroke"))
        T = stroke_s * math.sqrt(max(abs(end - p.u.last()), 0.1) / 0.6)
        v_end = h.clip_v(vs[band] + math.tan(slopes[band]) * abs(end - starts[band]))
        t, hook = h.stroke(t, T, end, v_end, either_way=False)
        t = h.scrubs(t, end, v_end, hook, -1.0 if end < starts[band] else 1.0, f"band{band}_scrub")
        if band < bands - 1:
            t = h.shift(t, shift_s, starts[band + 1], vs[band + 1], f"shift{band}")
    return h.retreat(t, retreat_s)


def felt_bounds(L, plan, dt=0.005):
    """(u min, u max, v min, v max) of the felt's corners over the plan while it touches."""
    hw, hl = L.ERASER["felt_width"] / 2, L.ERASER["felt_length"] / 2
    corners = np.array([[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl]])
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for t in np.arange(0.0, plan.now(), dt):
        u, _, v, _, d, _, yaw, _ = plan.sample(t)
        if d < -0.0005:
            continue
        # yaw turns the felt about the normal; the palm's base maps the felt's y to -side v
        c, s = math.cos(yaw), math.sin(yaw)
        uv = np.array([u, v]) + corners @ np.array([[c, -s], [s, c]]).T * [1.0, -L.SIDE]
        lo, hi = np.minimum(lo, uv.min(axis=0)), np.maximum(hi, uv.max(axis=0))
    return float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])


class Wipe:
    """The palm's target (14 values: pose, finger gap, velocity) along ``plan`` (a rough_plan made with the
    hand's normal slide stiffness). The fingers squeeze the eraser with GRIP_FORCE inside their linear range
    (``k_finger``): at their force limit (gap 0) the held eraser was free to slide along the closing axis."""

    GRIP_FORCE = 30.0  # N, each finger

    def __init__(self, L, plan, k_finger):
        self.L, self.plan = L, plan
        self.grip_width = float(L.ERASER["width"] - 2 * self.GRIP_FORCE / k_finger)
        self.origin, self.eu, self.ev, self.n = L.board_frame()

    def __call__(self, t):
        L = self.L
        u, du, v, dv, d, dd, yaw, dyaw = self.plan.sample(t)
        tx, dtx, ty, dty = self.plan.tilt(t)
        position = self.origin + u * self.eu + v * self.ev + (L.GRIP["palm_offset"] - d) * self.n
        velocity = du * self.eu + dv * self.ev - dd * self.n
        # The tilts are small: their rates are about the yawed palm's x (eu turned by the yaw about n) and y.
        x_axis = math.cos(yaw) * self.eu - L.SIDE * math.sin(yaw) * self.ev
        omega = dyaw * self.n + dtx * x_axis + dty * np.cross(self.n, x_axis)
        return np.concatenate([position, L.palm_quat(yaw, tx, ty), [self.grip_width], velocity, omega])
