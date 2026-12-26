"""Two-part arrangement of the Ode to Joy theme in C. Score drives only the robot."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.household.bead_sweeping.motion import Drive

from .fingers import INITIAL, SLICES, Hand
from .scene import PITCH, WHITE, xof

BEAT = 0.416
START = 0.80
DURATION = 15.0
ARM_SEED = (
    [-1.473, 1.39, 0.964, -2.59, -1.196, 3.621, -1.502],
    [0.715, 0.577, -0.457, -2.066, -1.779, 2.089, 1.892],
)


def melody():
    # (beat, degree, gate in beats). Numbers 1 through 5 span C to G.
    for n, ending in [
        (0, [(12, 3, 1.28), (13.5, 2, 0.35), (14, 2, 1.5)]),
        (16, [(12, 2, 1.23), (13.5, 1, 0.33), (14, 1, 1.78)]),
    ]:
        for i, k in enumerate([3, 3, 4, 5, 5, 4, 3, 2, 1, 1, 2, 3]):
            yield n + i, k, 0.70 if i in (0, 3, 8, 11) else 0.907
        for i, k, t in ending:
            yield n + i, k, t


def score():
    right = [(u, 1, k - 1, t) for u, k, t in melody()]
    left = []
    for bar, chord in enumerate(
        ["135", "245", "135", "245", "135", "245", "135", "251"]
    ):
        if bar == 7:
            for at, notes, span in [(0, "25", 1.5), (2, "135", 1.78)]:
                left.extend((bar * 4 + at, 0, 5 - int(k), span) for k in notes)
        elif bar == 3:
            left.extend(
                (bar * 4 + i, 0, 5 - int(k), 0.82) for i, k in enumerate("2532")
            )
        else:
            for i, notes in enumerate([chord[0], chord[1:], chord[0], chord[1:]]):
                for k in notes:
                    left.append((bar * 4 + i, 0, 5 - int(k), 0.82 if i % 2 else 1.26))
    rows = []
    for beat, s, i, span in right + left:
        key = WHITE[(16 + 4 - i if not s else 23 + i)]
        t = (
            START
            + BEAT * beat
            + 0.012 * np.sin(beat * 1.574)
            + (0 if s else 0.006 * i - 0.018)
        )
        rows.append((t, s, i, key, span * BEAT))
    return sorted(rows)


SCORE = score()


def plan(m, s, times, depth, lift):
    u = Hand(m, s, xof(48 if not s else 60) + PITCH * (1.5 + s))
    arm = np.array(ARM_SEED[s])
    way = []
    for beat in [-1, None, *range(0, 32, 2), 31.85, 32.85, 34.3]:
        if beat in (-1, None, 32.85, 34.3):
            t = {-1: 0, None: 0.59, 32.85: 14.52, 34.3: 15.02}[beat]
            x, y, z = (0.0, 0.0, 0.0) if beat is None else (u.sign * -17.0, -50.0, 76.0)
        else:
            t = START + BEAT * beat
            i = min((r for r in SCORE if r[1] == s), key=lambda r: abs(t - r[0]))[2]
            x = u.sign * (2 - i) * 1.54
            y = 2.9 * np.sin(beat * 0.72 + s)
            z = 0.28 * np.sin(1.3 * beat + s)
        arm, err = u.arm(np.array([x, y, z + lift]) * 0.001, arm)
        if err > 0.0003:
            raise ValueError((s, t, arm, err))
        way.append(np.r_[t, arm])
    w = np.array(way)
    q = np.tile(INITIAL, (len(times), 1))
    for i, ix in enumerate(SLICES):
        rest, a = u.solve(i, 6.2 + (0.65 if i in (1, 3) else 0))
        low, b = u.solve(
            i,
            -depth - (0.84 if i == 0 else 0.36 if i == 4 else 0),
            rest,
            dy=-10 if i else -2.0,
        )
        if max(np.max(abs(a)), np.max(abs(b))) > 1.1:
            raise ValueError((a, b))
        knots = [(0, 0)]
        for t, side, k, note, dur in SCORE:
            if side != s or k != i:
                continue
            advance = (
                (0.124 if s else 0.151)
                + 0.012 * np.sin(1.35 * t + 0.43 * i)
                - 0.007 * np.cos(2 * np.pi * (t - START) / (4 * BEAT))
            )
            strength = 1.0 + 0.010 * np.sin(t * 1.5)
            if knots[-1][0] > t - advance:
                knots[-2] = (knots[-2][0] - 0.052, knots[-2][1])
                knots[-1] = (t - 0.084, 0)
                advance = 0.083
            knots.extend(
                [
                    (t - advance, 0),
                    (t + 0.022, strength),
                    (t + dur - 0.046, strength * 0.965),
                    (t + dur + 0.057, 0),
                ]
            )
        knots.append((DURATION + 0.03, 0))
        kt, amp = np.array(knots).T
        q[:, ix] = (
            rest[ix] + (low[ix] - rest[ix]) * PchipInterpolator(kt, amp)(times)[:, None]
        )
    wrist = PchipInterpolator(w[:, 0], w[:, 1:], axis=0)(times)
    return np.c_[wrist, q]


class Controller(Drive):
    def __init__(self, m, t, depth, lift):
        samples = np.linspace(0, DURATION, round(DURATION * 250) + 1)
        path = np.hstack([plan(m, s, samples, depth, lift) for s in (0, 1)])
        spline = CubicSpline(samples, path, bc_type="clamped")
        self.pos, self.vel, self.acc = [spline(t, j) for j in range(3)]
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.qdd = np.zeros(m.nv)
        self.forces = np.empty(m.nv)
