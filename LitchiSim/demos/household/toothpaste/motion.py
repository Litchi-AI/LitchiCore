"""Closed fingers carry the tools. Only robot joints receive drive torques."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from demos.household.bead_sweeping.motion import Drive
from demos.industrial.insole_trimming import geometry as g

from .scene import BRUSH, HEAD, TIP, TOP, TUBE, M

END = 8.65
A = 1.01
Z = 78
Y = 9
X = -24
GAP = 5.65


def targets(side, control):
    if not side:
        p = 0.646
        k = 0.853 if control != "no-squeeze" else p
        a = 0.0
        tip = X + 10.35
        hold = 0.728 if k > p else p
        x = tip - TIP * np.cos(A)
        z = Z + TOP + GAP + TIP * np.sin(A) + (16 if control == "high" else 0)
        y = Y + 0.65 + (24 if control == "miss" else 0)
        mid = p + 0.42 * (k - p)
        x0, y0, _ = TUBE
        return [
            [0, x0, y0, 85, a, 0],
            [0.61, x0, y0, 12.4, a, 0],
            [0.68, x0, y0, 12.4, a, 0],
            [0.97, x0, y0, 12.4, p, 0],
            [1.12, x0, y0, 12.4, p, 0],
            [1.66, -135, y0, 111, p, 0.08],
            [2.06, -112, y0, 154, p, 0.39],
            [2.65, -104, 8, 200, p, 0.85],
            [3.06, x, y, z + 11, p, A],
            [3.35, x, y, z, p, A],
            [3.52, x, y, z, p, A],
            [3.97, x, y, z, mid, A],
            [4.12, x - 1, y + 0.25, z + 0.4, p + 0.61 * (k - p), A],
            [4.51, x - 8, y + 0.71, z + 0.7, k, A],
            [4.76, x - 11.5, y + 0.95, z + 0.35, k - 0.064 if k > p else p, A],
            # Finish the stroke low while the grip relaxes, then lift.
            [4.82, x - 12, y + 0.95, z - 0.58, k - 0.104 if k > p else p, A],
            [4.92, x - 14, y + 0.95, z + 0.77, hold, A],
            [5.0, x - 15, y + 0.95, z + 16.12, hold, A],
            [5.08, x - 16, y + 0.95, z + 26, hold, A],
            [5.4, -106, Y, 212, hold, 0.83],
            [5.98, -136, y0, 145, hold, 0.35],
            [6.52, x0, y0, 57, hold, 0],
            [6.9, x0, y0, 12.4, hold, 0],
            [7.0, x0, y0, 12.4, hold, 0],
            [7.28, x0, y0, 12.4, a, 0],
            [7.8, x0, y0, 86, a, 0],
        ]
    x = X - HEAD
    x0, y0, _ = BRUSH
    h = 1.612
    roll = np.deg2rad(64.0) if control == "tilt" else 0.0
    flick = control == "shake"
    return [
        [0, x0, y0, 81, 0.92, 0],
        [0.6, x0, y0, 9.6, 0.92, 0],
        [0.72, x0, y0, 9.6, 0.92, 0],
        [1, x0, y0, 9.6, h, 0],
        [1.16, x0, y0, 9.6, h, 0],
        [1.8, x0, y0, 73, h, 0],
        [2.65, x, Y, Z, h, 0],
        [5.13, x, Y, Z, h, 0],
        [5.93, 134, -43, 105, h, 0],
        [6.36, 145, -58, 105, h, 0],
        *(
            [
                [6.62, 145, -58, 105, h, 0],
                [6.87, 145, -20, 105, h, 0],
                [7.04, 145, -87, 105, h, 0],
                [7.21, 145, -27, 105, h, 0],
                [7.47, 145, -58, 105, h, 0],
            ]
            if flick
            else []
        ),
        [7.5, 145, -58, 105, h, roll],
        [7.8, 145, -58, 105, h, roll],
    ]


def path(m, side, control):
    pts = np.asarray(targets(side, control))
    pts[:, 0] += 0.85 * np.clip((pts[:, 0] - 3.52) / 1.30, 0.0, 1.0)
    t = np.arange(0, END + 0.001, 0.05)
    ik = g.IK(m, side)
    q = np.array([-1.42, 1.02, 1.06, -2.09, -0.07, 2.25, -2.74]) if side else None
    out = []
    for x, y, z, k, pitch in PchipInterpolator(pts[:, 0], pts[:, 1:])(t):
        rot = (
            g.rot("x", pitch) @ g.rot("z", np.pi / 2)
            if side
            else g.rot("y", pitch) @ g.rot("x", pitch * 0.27)
        )
        q = ik.solve(np.array([x, y, z]) * M, rot, q)
        out.append(np.r_[q, g.GRIP + k * (g.SHUT - g.GRIP)])
    return CubicSpline(t, out, axis=0)


class Servo(Drive):
    def __init__(self, m, t, control):
        l, r = path(m, 0, control), path(m, 1, control)
        self.pos, self.vel, self.acc = [np.hstack([l(t, j), r(t, j)]) for j in range(3)]
        self.kd = 1.5 * np.sqrt(self.gains * m.dof_armature[self.finger])
        self.forces = np.empty(m.nv)
        self.qdd = np.zeros(m.nv)
        self.unload = 0.0
        # Two opposing pads with friction 0.5 carry the weight at N = mg
        # per side. Allow twice this load on the way back to the counter.
        self.carry_limit = (
            2 * m.body_subtreemass[m.body("tube").id] * abs(m.opt.gravity[2])
        )

    def relax(self, i, stride, t, thumb_load):
        """Ease the left grasp at 100 Hz using the last measured normal load."""
        if 6.05 <= t < 7.37:
            excess = max(0.0, thumb_load - self.carry_limit)
            self.unload = min(0.035, self.unload + 0.0012 * excess)
        if self.unload > 0 and t < 8.13:
            # Blend out the offset with the release of the grasp.
            scale = min(1.0, (8.13 - t) / 0.28)
            self.pos[i : i + stride, 7:29] -= scale * self.unload * (g.SHUT - g.GRIP)
