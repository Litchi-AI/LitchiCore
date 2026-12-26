"""Pick up, dip, compress underwater, lift, wring twice and set down."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.household.bead_sweeping.motion import Drive
from demos.industrial.insole_trimming import geometry as g

from .scene import BOWL, PICK

SOAK = 3.60
NOMINAL = 7.6 + SOAK
ROLL = 0.44
OFFSET = 0.80 + SOAK + ROLL
END = 9.28 + SOAK + ROLL


def plan(
    m,
    hold=-0.10,
    crush=1.33,
    low=0.015,
    angle=-0.565,
    mode="wring",
    dip=0.028,
    flat=0.26,
    pump=0.73,
    carry_bias=0.20,
):
    ik = g.IK(m, 1)
    a = PICK[1]
    b = BOWL[1]
    o = -1.79
    # Keep a small closure reserve as the full sponge leaves the water.
    carry = hold + carry_bias
    # t, y, height of finger pads, closure, roll
    keys = [
        [0, a + 0.046, 0.126, o, 0],
        [0.56, a, low, o, 0],
        [0.66, a, low, o, 0],
        [0.99, a, low, hold, 0],
        [1.10, a, low, hold, 0],
        [1.79, a - 0.04, 0.188, hold, 0.07],
        [2.5, b, 0.17, hold, flat],
        [3.20, b, dip + 0.006, hold, flat + 0.025],
        [3.52, b, dip, pump, flat],
        [3.70, b, dip, pump, flat],
        [4.17, b, dip, hold, flat],
        [4.95, b, dip, carry, flat],
        [5.62, b, 0.171, carry, -0.12],
        [2.52 + SOAK, b, 0.226, carry, angle],
    ]
    # The wet sponge rolls back toward the bowl as it leaves the tilted hand.
    release_y = a + 0.023
    wring = [
        [2.68, b, 0.226, carry, angle],
        [3.39, b - 0.006, 0.218, crush, angle - 0.13],
        [3.59, b - 0.006, 0.218, crush, angle - 0.13],
        [4.14, b, 0.221, carry, angle * 0.69],
        [4.42, b, 0.221, carry, angle * 0.69],
        [4.98, b + 0.006, 0.211, crush + 0.32, angle - 0.07],
        [5.20, b + 0.006, 0.211, crush + 0.32, angle - 0.07],
        [5.58, b, 0.208, carry, angle],
        [6.34, a - 0.023, 0.165, carry, 0.27],
        [6.91, release_y, low + 0.040, carry, 0.58],
        [6.935, release_y, low + 0.040, carry, 0.58],
        [7.25, release_y, low + 0.040, o, 0.58],
        [7.60, a + 0.038, 0.134, o, 0.2],
    ]
    w = np.vstack([keys, np.array(wring) + [SOAK, 0, 0, 0, 0]])
    if mode == "carry":
        w[:, 3] = np.minimum(w[:, 3], hold)
    if mode == "miss":
        w[:, 3] = o
    if mode == "idle":
        w[:, 1:] = w[0, 1:]
    t = np.linspace(0, NOMINAL, round(NOMINAL * 12.5) + 1)
    path = []
    q = None
    for y, z, k, theta in PchipInterpolator(w[:, 0], w[:, 1:])(t):
        q = ik.solve(np.array([0, y, z]), g.rot("x", theta), q)
        path.append(
            np.r_[
                [0, -0.48, 0, -2.19, 0, 1.8, -0.8],
                g.GRIP,
                q,
                g.GRIP + k * (g.SHUT - g.GRIP),
            ]
        )
    # Give the wrist enough time through the approach and fast roll.
    actual = t.copy()
    for center, spread, extra in [
        (0.05, 0.12, 0.16),
        (2.04, 0.249, 0.64),
        (5.78, 0.215, ROLL),
        (6.04 + SOAK, 0.25, 0.35),
        (7.50 + SOAK, 0.19, END - NOMINAL - 0.80 - ROLL - 0.35),
    ]:
        w = np.exp(-0.5 * ((t[1:] - 0.04 - center) / spread) ** 2)
        actual[1:] += extra * np.cumsum(w) / w.sum()
    return CubicSpline(actual, path, bc_type="clamped")


class Controller(Drive):
    def __init__(self, m, t, **kwargs):
        spline = plan(m, **kwargs)
        self.pos, self.vel, self.acc = [spline(t, j) for j in range(3)]
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.qdd = np.zeros(m.nv)
        self.forces = np.empty(m.nv)
