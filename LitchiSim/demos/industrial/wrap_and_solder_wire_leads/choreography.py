"""Tool-space timelines: where the tweezers tip goes, how hard the fingers squeeze, when the leads are held.

The wrap follows the reference: the closed tips push the stripped end round its post, then the open jaws straddle
the post and squeeze the hook tight. Positions are tool points in world coordinates; the robot cell turns them into
hand poses.
"""
from __future__ import annotations

import numpy as np


def ease(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


class Path:
    """Piecewise point path: minimum-jerk lines and arcs about a vertical axis, starting at t = 0."""

    def __init__(self, p):
        self.p, self.t, self.segs = np.asarray(p, float), 0.0, []

    def _add(self, t1, f):
        self.segs.append((self.t, t1, f))
        self.t = t1
        self.p = f(1.0)
        return self

    def hold(self, t1):
        p = self.p.copy()
        return self._add(t1, lambda s: p)

    def line(self, t1, p1):
        p0, p1 = self.p.copy(), np.asarray(p1, float)
        return self._add(t1, lambda s: p0 + s * (p1 - p0))

    def arc(self, t1, centre, sweep_deg, rho1=None, ramp=1.0):
        """Round the vertical axis through ``centre`` by sweep (counter-clockwise positive), radius blending to
        rho1 over the first ``ramp`` fraction of the sweep, height kept."""
        c = np.asarray(centre, float)
        d = self.p - c
        rho0, phi0 = np.hypot(d[0], d[1]), np.arctan2(d[1], d[0])
        phi1 = phi0 + np.radians(sweep_deg)
        rho1 = rho0 if rho1 is None else rho1
        z = self.p[2]

        def at(s):
            rho, phi = rho0 + min(s / ramp, 1.0) * (rho1 - rho0), phi0 + s * (phi1 - phi0)
            return c + [rho * np.cos(phi), rho * np.sin(phi), z - c[2]]
        return self._add(t1, at)

    def __call__(self, t):
        for t0, t1, f in self.segs:
            if t < t1:
                return f(float(ease((t - t0) / max(t1 - t0, 1e-9)))) if t >= t0 else f(0.0)
        return self.p.copy()


class Ramp:
    """Scalar schedule: linear ramps between (t, value) keys."""

    def __init__(self, v0=0.0):
        self.t, self.v = [0.0], [float(v0)]

    def to(self, t0, t1, v):
        self.t += [t0, t1]
        self.v += [self.v[-1], float(v)]
        return self

    def __call__(self, t):
        return float(np.interp(t, self.t, self.v))


def polar(post, side, rho, phi_deg, dz=0.0):
    """Point round a post; angles are mirrored in y for a lead that passes the post on the +y side."""
    a = np.radians(phi_deg) * (-side)
    return np.asarray(post, float) + [rho * np.cos(a), rho * np.sin(a), dz]


def push_ramp(w: dict) -> float:
    """Fraction of the wrap sweep over which the push radius grows to its end value."""
    return min(float(w["push_ramp_deg"]) / float(w["wrap_deg"]), 1.0)


def wrap_timeline(cfg: dict, posts, sides, t0: float, *, start=None):
    """Tweezers tip path, finger squeeze schedule and per-lead windows for wrapping every lead in turn."""
    w = cfg["wrap"]
    lift, tip_dz = float(w["lift"]), float(w["tip_below_axis"])
    first = polar(posts[0], sides[0], w["approach_radius"], w["approach_deg"], lift - tip_dz)
    path = Path(first if start is None else start)
    squeeze = Ramp(0.0)
    t = t0
    path.hold(t)
    windows = []
    for post, side in zip(posts, sides):
        a = polar(post, side, w["approach_radius"], w["approach_deg"], -tip_dz)
        tk = t
        path.line(tk + 0.5, a + [0, 0, lift])
        squeeze.to(tk, tk + 0.3, w["push_squeeze"])
        path.line(tk + 0.9, a)
        turn = -side   # a lead on the -y side wraps clockwise seen from above
        path.arc(tk + 1.2, post, turn * (float(w["contact_deg"]) - float(w["approach_deg"])), w["push_radius"])
        path.arc(tk + 1.2 + float(w["wrap_s"]), post, -turn * float(w["wrap_deg"]),
                 float(w["push_radius_end"]), push_ramp(w))
        t = tk + 1.2 + float(w["wrap_s"])
        end = path.p.copy()
        path.line(t + 0.25, end + [0, 0, lift])
        squeeze.to(t + 0.25, t + 0.45, 0.0)
        path.line(t + 0.55, np.asarray(post) + [0, 0, lift - tip_dz])
        path.line(t + 0.9, np.asarray(post) + [0, 0, -float(w["crimp_below_axis"])])
        squeeze.to(t + 0.95, t + 1.25, w["crimp_squeeze"])
        path.hold(t + 1.55)
        squeeze.to(t + 1.55, t + 1.75, 0.0)
        # the fingers let go and the leaf springs open the tips before the tweezers rise (a lift with the tips still
        # closed on the hook drags its end up and unwinds it)
        path.hold(t + 1.9)
        path.line(t + 2.4, np.asarray(post) + [0, 0, lift])
        windows.append((tk, t + 2.4))
        t += 2.4
    return path, squeeze, windows
