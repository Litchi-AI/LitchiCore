"""What both boards' writing and history share: a hand that puts ideal polylines through a person's wobble and
tremor, its lines and arrows, and the pose paths and felt forces of an old board's wipes. A medium's font, hand
and history are in chalk_board.py and marker_board.py; everything there is seeded, so a board is a function of its
seed.
"""

import math

import numpy as np

from .field import smooth_noise

STEP = 0.00125  # m between the poses of an old-board wipe (at 2 mm the edges printed faint lines)
SHARP = math.radians(60)  # corners at least this sharp survive soften()


def arc(cx, cy, rx, ry, a0, a1, n=20):
    t = np.radians(np.linspace(a0, a1, n))
    return list(zip(cx + rx * np.cos(t), cy + ry * np.sin(t), strict=True))


def turns(pts):
    """The turn (rad) at each inner vertex of a polyline."""
    d = np.diff(pts, axis=0)
    return np.abs((np.diff(np.arctan2(d[:, 1], d[:, 0])) + np.pi) % (2 * np.pi) - np.pi)


def soften(pts, sharp=SHARP, rounds=2):
    """Chaikin corner cutting of a polyline's gentle vertices; corners sharper than ``sharp`` stay."""
    for _ in range(rounds):
        if len(pts) < 3:
            return pts
        turn = turns(pts)
        out = [pts[0]]
        for k in range(1, len(pts) - 1):
            out += [pts[k]] if turn[k - 1] > sharp else [0.75 * pts[k] + 0.25 * pts[k - 1], 0.75 * pts[k] + 0.25 * pts[k + 1]]
        pts = np.array(out + [pts[-1]])
    return pts


class Hand:
    """A person's hand turning ideal polylines into a medium's strokes (``stroke``, in the subclass): the line's
    wobble and tremor, lines that overshoot and bow, arrows. A subclass sets ``overshoot`` and ``bow`` (m) and
    ``head`` (m) and ``head_deg`` for arrows."""

    def __init__(self, rng, wobble_mm, tremor_mm):
        self.rng, self.wobble, self.tremor = rng, wobble_mm * 1e-3, tremor_mm * 1e-3

    @staticmethod
    def path(points, dot):
        """A softened polyline resampled every 0.8 mm (a single point: a ``dot`` m stroke): (its vertices, their
        arc length, the samples' arc length, the samples' u, v)."""
        pts = soften(np.asarray(points, float))
        if len(pts) == 1:
            pts = np.vstack([pts, pts + [dot, dot]])
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        t = np.linspace(0, s[-1], max(int(s[-1] / 0.0008), 2))
        return pts, s, t, np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)

    def shake(self, uv, scale):
        """The hand's wobble (over ``scale`` samples) and tremor along a stroke of more than 3 samples, in place."""
        n, rng = len(uv), self.rng
        if n > 3:
            uv += self.wobble * np.stack([smooth_noise(rng, n, scale), smooth_noise(rng, n, scale)], axis=1)
            uv += self.tremor * np.stack([smooth_noise(rng, n, 1.5, 1), smooth_noise(rng, n, 1.5, 1)], axis=1)
        return uv

    def line(self, a, b, overshoot=None):
        """A straight stroke whose ends overshoot by up to ``overshoot`` m, with a slight bow."""
        overshoot = self.overshoot if overshoot is None else overshoot
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        a = a - d * self.rng.uniform(0, overshoot)
        b = b + d * self.rng.uniform(0, overshoot)
        mid = (a + b) / 2 + np.array([-d[1], d[0]]) * self.rng.normal(0, self.bow)
        return self.stroke([a, mid, b])

    def arrow(self, tail, tip, head=None):
        tail, tip = np.asarray(tail, float), np.asarray(tip, float)
        d = (tip - tail) / np.linalg.norm(tip - tail)
        out = [self.line(tail, tip, 0.002)]
        for sign in (1, -1):
            a = math.radians(self.head_deg * sign)
            back = -np.array([d[0] * math.cos(a) - d[1] * math.sin(a), d[0] * math.sin(a) + d[1] * math.cos(a)])
            out.append(self.stroke([tip, tip + back * (self.head if head is None else head)]))
        return out


def path_poses(L, u, v, yaw):
    """(n, 7) eraser poses, felt face on the board, for face coordinates and yaws (arrays)."""
    u, v, yaw = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(yaw, float))
    position = L.board_point(u[:, None], v[:, None])
    quat = np.array([L.palm_quat(y) for y in yaw])
    return np.concatenate([position, quat], axis=1)


def felt_forces(L, force, tilt):
    """(cells,) N: ``force`` spread over the felt, rising by ``tilt`` toward the felt's +x side."""
    x = L.felt_cells()[:, 0] / (L.ERASER["felt_width"] / 2)
    w = np.clip(1 + tilt * x, 0.05, None)
    return (force * w / w.sum()).astype(np.float32)
