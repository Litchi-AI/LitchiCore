"""Clay previz of the courier-bag shot on the shared dual-FR3 + Sharpa Wave workcell, rendered with OVRTX.

A kinematic proxy, no film physics. The left hand lifts the bag by its upper side and holds it up facing the main
camera; the right hand tears the top strip off along the line and drops it; then both hands pull the mouth open.
The bag is a pillow over a folded T-shirt carried in its own frame, the strip a ribbon that peels across the top,
and the mouth opens by displacing the panels with the pinching hands. The robot is the workcell's dual FR3 carrier
with an official Sharpa Wave on each wrist, posed every frame by the workcell IK (``DualFr3SharpaKinematics``).
Two views, wide and main, are rendered and set side by side.

    uv run --locked --group ovrtx --python 3.12 python -m demos.household.courier_bag.tools.previz --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from litchisim.engine.robot.workcell.motion import minimum_jerk

ROOT = Path(__file__).resolve().parents[4]
FR3_SPEED_LIMITS = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 5.26, 5.26])
CONFIG = Path(__file__).with_name("previz.yaml")
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
BEATS = (  # (start, end, caption) shown under the video
    (0.0, 1.0, "1  left hand holds the bag's left side / right hand on the tear tab"),
    (1.0, 5.0, "2  right hand tears the strip off from right to left / lets it fall"),
    (5.0, 6.5, "3  right hand grips the far panel's top edge"),
    (6.5, 9.9, "4  left hand lets go / turns round the bag's left edge / grips the near panel's top edge"),
    (9.9, 11.7, "5  both hands pull the mouth open"),
    (11.7, 12.7, "6  hold"),
)


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _ramp(t, a, b):
    return minimum_jerk((t - a) / (b - a))


def hand_rotation(finger, palm) -> Rotation:
    """Sharpa TCP frame from world directions: local z along the fingers, local x out of the palm."""
    z = _unit(finger)
    x = _unit(np.asarray(palm, float) - np.dot(palm, z) * z)
    return Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z]))


# ---------------------------------------------------------------- robot


class Workcell:
    """The dual-FR3 carrier with the official left Wave on the left wrist and the right Wave on the right one."""

    def __init__(self, cfg: dict):
        from .previz_robot import DualWaveKinematics

        cfg = dict(cfg)
        hold = cfg.pop("hold_joints")
        for key in ("carrier_mjcf", "sharpa_mjcf", "fr3_visual_mesh_dir"):
            path = Path(cfg[key]).expanduser()
            cfg[key] = str(path if path.is_absolute() else ROOT / path)
        self.kin = kin = DualWaveKinematics(cfg)
        q_open = kin.profile_q("OPEN")
        q_grip = kin.profile_q("SLICE_GRASP")
        for name, value in hold.items():
            q_grip[kin._hand_qadr[name]] = float(value)
        # left-model joint values; the right hand takes the same values (its model is the mirror image)
        self.q = {"left": dict(open=q_open, grip=q_grip, pre=0.5 * (q_open + q_grip))}
        self.q["right"] = {k: kin.mirror_q(v) for k, v in self.q["left"].items()}
        # grip point in each TCP frame: midway between the thumb and index pads, which face each other along the
        # palm normal (TCP x), the thumb on the palm side
        kin.set_dual_arm_q(kin.default_left_q, kin.default_right_q)
        kin.set_dual_hand_q(self.q["left"]["grip"], self.q["right"]["grip"])
        self.grip_local, self.grip_gap = {}, {}
        for side, tcp, pads in (("left", kin.left_tcp_pose(), kin.tactile_centers()),
                                ("right", kin.right_tcp_pose(), kin.right_tactile_centers())):
            to_local = Rotation.from_quat(tcp[3:]).inv()
            self.grip_local[side] = to_local.apply(0.5 * (pads["thumb"] + pads["index"]) - tcp[:3])
            self.grip_gap[side] = to_local.apply(pads["thumb"] - pads["index"])
        kin.set_dual_hand_q(self.q["left"]["open"], self.q["right"]["open"])
        self.ql, self.qr = kin.default_left_q.copy(), kin.default_right_q.copy()
        self.reseeded = []
        self.reseed_budget = 10 ** 9  # random-restart rounds allowed (Choreography sets a budget per (re)plan)

    def tcp(self, side, point, rotation: Rotation) -> np.ndarray:
        return np.r_[np.asarray(point, float) - rotation.apply(self.grip_local[side]), rotation.as_quat()]

    def grip_point(self, side, tcp) -> np.ndarray:
        return tcp[:3] + Rotation.from_quat(tcp[3:]).apply(self.grip_local[side])

    def _solve(self, side: str, tcp, previous, t: float):
        """IK from the previous frame; if that fails, the converged reseed closest to it."""
        solve = getattr(self.kin, f"solve_{side}_tcp")
        try:  # once the reseed budget is spent, failing frames are given up quickly
            return solve(tcp, previous, max_iterations=900 if self.reseed_budget > 0 else 50)
        except RuntimeError:
            pass
        if self.reseed_budget <= 0:  # spent: no random restarts (a re-plan must not stall on an unreachable pose)
            raise RuntimeError(f"{side} arm cannot reach its target at t = {t:.2f} s (no reseeds left)")
        self.reseed_budget -= 1
        rng = np.random.default_rng(abs(int(t * 1000)))
        default = getattr(self.kin, f"default_{side}_q")
        found = []
        for seed in [default] + [previous + rng.uniform(-0.8, 0.8, 7) for _ in range(24)]:
            try:
                found.append(solve(tcp, seed))
            except RuntimeError:
                continue
        if not found:
            raise RuntimeError(f"{side} arm cannot reach its target at t = {t:.2f} s: {np.round(tcp, 3)}")
        self.reseeded.append((side, round(t, 3)))
        return min(found, key=lambda q: np.abs(q - previous).max())

    def pose(self, t, left_tcp, right_tcp, left_hand_q, right_hand_q) -> tuple[float, float]:
        """IK both arms from the previous frame and return the TCP position errors (m)."""
        kin = self.kin
        self.ql = self._solve("left", left_tcp, self.ql, t)
        self.qr = self._solve("right", right_tcp, self.qr, t)
        kin.set_dual_arm_q(self.ql, self.qr)
        kin.set_dual_hand_q(left_hand_q, right_hand_q)
        return (float(np.linalg.norm(kin.left_tcp_pose()[:3] - left_tcp[:3])),
                float(np.linalg.norm(kin.right_tcp_pose()[:3] - right_tcp[:3])))


class Track:
    """TCP keys in time: minimum-jerk between eased keys, linear between dense path samples."""

    def __init__(self):
        self.t, self.pose, self.ease = [], [], []

    def add(self, t, pose, ease=True):
        if self.t and t <= self.t[-1]:
            raise ValueError(f"track keys must increase in time: {t} after {self.t[-1]}")
        self.t.append(float(t))
        self.pose.append(np.asarray(pose, float))
        self.ease.append(bool(ease))
        return self

    def hold(self, t):
        return self.add(t, self.pose[-1])

    def __call__(self, t):
        k = int(np.searchsorted(self.t, t, side="right"))
        if k == 0:
            return self.pose[0]
        if k == len(self.t):
            return self.pose[-1]
        a, b = self.pose[k - 1], self.pose[k]
        u = (t - self.t[k - 1]) / (self.t[k] - self.t[k - 1])
        u = minimum_jerk(u) if self.ease[k] else u
        rot = Slerp([0.0, 1.0], Rotation.from_quat(np.stack([a[3:], b[3:]])))(u)
        return np.r_[a[:3] + u * (b[:3] - a[:3]), rot.as_quat()]


class HandTrack:
    def __init__(self, keys):
        self.keys = keys  # [(t, q)], minimum-jerk blends

    def __call__(self, t):
        ts = [k[0] for k in self.keys]
        k = int(np.searchsorted(ts, t, side="right"))
        if k == 0:
            return self.keys[0][1]
        if k == len(ts):
            return self.keys[-1][1]
        (ta, qa), (tb, qb) = self.keys[k - 1], self.keys[k]
        return qa + minimum_jerk((t - ta) / (tb - ta)) * (qb - qa)


# ---------------------------------------------------------------- the bag proxy


def bag_frame(u_axis, v_axis) -> Rotation:
    """Rotation whose columns are the bag's u (across), v (up the bag) and n (out of the front) in the world."""
    u = _unit(u_axis)
    v = _unit(np.asarray(v_axis, float) - np.dot(v_axis, u) * u)
    return Rotation.from_matrix(np.column_stack([u, v, np.cross(u, v)]))


class Bag:
    """A 300 x 400 mm mailer in its own frame: u across (+u towards the left hand's side, the notch at -u),
    v up from the bottom seam (the tear line at v = Lb), n out of the front panel. Its shape is soft: a pillow
    over the folded T-shirt that settles to the bottom when it hangs, with soft bottom corners."""

    def __init__(self, cfg: dict, timing: dict):
        import trimesh

        self.W = float(cfg["width"])
        self.Lb = float(cfg["body_length"])
        self.w = float(cfg["strip_width"])
        self.tab = float(cfg["tab_length"])
        self.H = float(cfg["height"])
        self.shirt_size = np.asarray(cfg["shirt_size"], float)  # across u, along v, through n
        self.timing = timing
        self.gap = 0.0004  # each panel's offset from the mid-plane at the seams
        nu, nv = 68, 84
        U, V = np.meshgrid(np.linspace(-self.W / 2, self.W / 2, nu), np.linspace(0, self.Lb, nv), indexing="ij")
        self.U, self.V = U.ravel(), V.ravel()
        idx = np.arange(nu * nv).reshape(nu, nv)
        a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
        self.panel_tris = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]]).astype(np.int32)
        du = self.W / 2 - np.abs(self.U)
        dv = np.minimum(self.V, self.Lb - self.V)
        self.pillow = self.H * _smooth(du / 0.05) * _smooth(dv / 0.05)
        # strip ribbon: s = 0 at the tab tip, s = tab at the notch-side seam, s = L at the far seam
        self.L = self.tab + self.W
        self.s = np.linspace(0.0, self.L, int(round(self.L / 0.001)) + 1)
        self.s_hold = 0.5 * self.tab
        self.rest = np.c_[self.s - self.W / 2 - self.tab, np.full_like(self.s, self.Lb + self.w / 2),
                          np.zeros_like(self.s)]
        self.across = np.linspace(-0.5, 0.5, 7)
        n, m_across = len(self.s), len(self.across)
        k = np.arange(n - 1)
        quads = np.concatenate([np.c_[k * m_across + j, (k + 1) * m_across + j, (k + 1) * m_across + j + 1,
                                      k * m_across + j + 1] for j in range(m_across - 1)])
        self.strip_tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).astype(np.int32)
        # perforation dashes (6 mm cut, 4 mm tie) on the strip's line edge, printed through on both faces
        starts = np.arange(int(self.tab / 0.001) + 2, n - 7, 10)
        self.dash_idx = np.stack([starts + j for j in range(7)], axis=1)
        m = self.dash_idx.shape[0]
        base = (np.arange(m) * 14)[:, None]
        j = np.arange(6)[None, :]
        q = np.stack([base + 2 * j, base + 2 * j + 2, base + 2 * j + 3, base + 2 * j + 1], axis=-1).reshape(-1, 4)
        one = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        self.dash_tris = np.concatenate([one, one[:, ::-1] + m * 14]).astype(np.int32)
        sphere = trimesh.creation.icosphere(subdivisions=4)
        self.shirt_unit = np.sign(sphere.vertices) * np.abs(sphere.vertices) ** 0.3
        self.shirt_faces = np.asarray(sphere.faces, np.int32)

    # soft shape: offsets along n for any points in the bag frame
    def soft(self, P, hang=0.0):
        P = np.array(P, dtype=np.float64, copy=True)
        if hang:
            # the free bottom corners of a hanging bag curl back a little
            for cu in (-self.W / 2, self.W / 2):
                r = np.hypot(P[..., 0] - cu, P[..., 1])
                P[..., 2] -= hang * 0.007 * _smooth(1 - r / 0.07)
        return P

    # panels and contents in the bag frame
    def thickness(self, hang):
        """Pillow thickness; held up, the T-shirt settles and the bag fattens towards the bottom."""
        return self.pillow * (1.0 + 0.35 * hang * (1.0 - 2.0 * self.V / self.Lb))

    def panels(self, lam, hang, gape=0.0, squeeze=None, front_pull=None, back_pull=None):
        """Front and back panel points. lam: the front's share of the thickness (0 = lying on its front); gape:
        how far the cut mouth's edges part; squeeze = (uv, n0, half gap, amount) of the holding pinch;
        *_pull = (grab u, displacement in the bag frame, reach along v)."""
        P = self.thickness(hang)
        mouth = _smooth((self.V - (self.Lb - 0.06)) / 0.06) * _smooth((self.W / 2 - np.abs(self.U)) / 0.06)
        front = np.c_[self.U, self.V, lam * P + self.gap + gape * mouth]
        back = np.c_[self.U, self.V, -(1.0 - lam) * P - self.gap - gape * mouth]
        if squeeze is not None:
            uv, n0, half, amount = squeeze
            r2 = (self.U - uv[0]) ** 2 + (self.V - uv[1]) ** 2
            k = amount * np.exp(-r2 / (2 * 0.012 ** 2))
            front[:, 2] = (1 - k) * front[:, 2] + k * (n0 + half)
            back[:, 2] = (1 - k) * back[:, 2] + k * (n0 - half)
        g = np.sin(np.pi * (self.U + self.W / 2) / self.W)
        for pts, pull in ((front, front_pull), (back, back_pull)):
            if pull is None:
                continue
            u0, disp, reach = pull
            g0 = np.sin(np.pi * (u0 + self.W / 2) / self.W)
            # the film within a finger's length of the pinch moves with the hand
            weight = _smooth((self.V - (self.Lb - reach)) / (reach - 0.025)) * _smooth(2.0 * g / g0)
            pts += weight[:, None] * np.asarray(disp)[None, :]
        return front, back

    def shirt(self, lam, hang):
        size = self.shirt_size
        centre = np.array([0.0, 0.5 * self.Lb - 0.015 * hang, (2 * lam - 1) * 0.5 * self.H])
        return self.shirt_unit * size / 2 + centre

    # strip
    def front_point(self, s):
        return np.array([s - self.W / 2 - self.tab, self.Lb + self.w / 2, 0.0])

    def peel_front(self, t):
        """The tear front runs at a steady pace, easing in and out over its first and last 12 %."""
        a, b = self.timing["peel_front"]
        x, r = float(np.clip((t - a) / (b - a), 0, 1)), 0.12
        vmax = 1 / (1 - r)
        if x < r:
            f = vmax * x * x / (2 * r)
        elif x > 1 - r:
            f = 1 - vmax * (1 - x) ** 2 / (2 * r)
        else:
            f = vmax * (x - r / 2)
        return self.tab + (self.L - self.tab) * f

    @staticmethod
    def _bezier(p0, p1, p2, p3, count=96):
        u = np.linspace(0, 1, count)[:, None]
        return (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u * u * p2 + u ** 3 * p3

    @staticmethod
    def _along(curve, fractions):
        """Points at arc-length fractions of a polyline."""
        seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
        cum = np.r_[0.0, np.cumsum(seg)]
        target = np.clip(fractions, 0, 1) * cum[-1]
        return np.stack([np.interp(target, cum, curve[:, k]) for k in range(3)], axis=1)

    def strip_local(self, t, Pl, pad_axis):
        """Centreline and width directions in the bag frame; Pl is the right grip point, pad_axis the right
        hand's thumb-index axis, both in the bag frame. The strip leaves the pads square to them."""
        c = self.rest.copy()
        hint = np.tile([0.0, 1.0, 0.0], (len(self.s), 1))
        if t < self.timing["tear"][0]:
            return c, hint, np.zeros(len(self.s), bool)
        sf = self.peel_front(t)
        part = (self.s < sf + 1e-9) & (self.s >= self.s_hold)
        span = max(sf - self.s_hold, 1e-6)
        frac = 1 - (self.s[part] - self.s_hold) / span
        A = self.front_point(sf)
        L = max(np.linalg.norm(Pl - A), 1e-3)
        dA = _unit([0.5, 1.0, 0.25])
        dP = _unit(0.35 * _unit(A - Pl) + np.array([0.0, -1.0, 0.0]))
        dP = _unit(dP - np.dot(dP, pad_axis) * pad_axis)  # in the pinch plane
        c[part] = self._along(self._bezier(A, A + dA * L / 3, Pl + dP * L / 3, Pl), frac)
        # it curls between the front and the fingers, square to the pads at both ends
        twist = 0.6 * np.sin(np.pi * (1 - frac))
        hint[part] = np.c_[np.zeros_like(twist), np.cos(twist), np.sin(twist)]
        return c, hint, part

    def strip_mesh(self, c, hint):
        T = _unit(np.gradient(c, axis=0))
        n = _unit(hint - np.sum(hint * T, axis=1, keepdims=True) * T)
        pts = c[:, None, :] + self.w * self.across[None, :, None] * n[:, None, :]
        N = np.cross(T, n)
        off = -self.w / 2 + 0.0016
        d = self.dash_idx
        line = c[d][:, :, None, :] + (off + np.array([-0.0007, 0.0007]))[None, None, :, None] * n[d][:, :, None, :]
        dash = np.concatenate([(line + 0.00035 * N[d][:, :, None, :]).reshape(-1, 3),
                               (line - 0.00035 * N[d][:, :, None, :]).reshape(-1, 3)])
        return pts.reshape(-1, 3), dash


class HeldBag:
    """The bag held up in front of the robot: u to the robot's left, v up, n away from the robot, so the far
    panel is the front (+n), the near panel the back and the tear line runs left to right, level."""

    def __init__(self, bag: Bag, cfg: dict):
        self.bag = bag
        self.R = bag_frame((0, 1, 0), (0, 0, 1))
        self.o = np.asarray(cfg["held"]["origin"], float)  # bottom seam centre, mid-plane

    def rigid(self, t):
        return self.R, self.o

    def place(self, P, t, hang=None, clamp=0.0004):
        """World positions of points in the bag frame, with the hanging bag's soft corners."""
        world = self.R.apply(self.bag.soft(P, 1.0 if hang is None else hang)) + self.o
        world[..., 2] = np.maximum(world[..., 2], clamp)
        return world


# ---------------------------------------------------------------- storyboard


def storyboard(cell: Workcell, bag: Bag, cfg: dict):
    """Both TCP tracks and hand tracks and the grab points the bag proxy needs. A grip's palm faces the bag and the
    back of the hand faces away from it; the side hold, the tab and the far panel are held from the far side like
    a newspaper (thumb on the face towards the robot), the near panel from the robot's side."""
    T = cfg["timing"]
    grips = cfg["grips"]
    W, Lb, w = bag.W, bag.Lb, bag.w
    rot = {name: hand_rotation(spec["fingers"], spec.get("palm", (0.0, 0.0, -1.0))) for name, spec in grips.items()}
    motion = HeldBag(bag, cfg)
    R, o = motion.rigid(0.0)
    q = cell.q

    def tcp(side, point, grip):
        return cell.tcp(side, R.apply(point) + o, R * rot[grip])

    vec = lambda grip, key: np.asarray(grips[grip][key], float)  # noqa: E731
    e0, e1 = T["tear"]
    f0, f1 = T["far"]
    m0, m1 = T["near"]
    o0, o1 = T["open"]
    gap = bag.gap + 0.004  # each panel's offset at the cut mouth

    # left hand: holds the left side, then turns its wrist ~90 deg clockwise onto the near panel's edge
    side = vec("side", "at")
    near_edge = np.array([*grips["near"]["at"], -gap])
    let_go = m0
    lt = Track()
    lt.add(0.0, tcp("left", side, "side"))
    lt.hold(let_go)
    lt.add(let_go + 0.3, tcp("left", side + (0.03, 0.0, 0.03), "side"))  # off the film: out and away
    lt.add(let_go + 2.25, tcp("left", side + vec("side", "lift"), "near"))  # round the bag's left edge
    lt.add(m1 - 0.3, tcp("left", near_edge + vec("near", "approach"), "near"))
    lt.add(m1, tcp("left", near_edge, "near"))
    if o0 > m1:
        lt.hold(o0)
    lt.add(o1, tcp("left", near_edge + vec("near", "pull"), "near"))
    lt.hold(T["duration"])
    ql = q["left"]
    lh = HandTrack([(0.0, ql["grip"]), (let_go, ql["grip"]), (let_go + 0.2, ql["pre"]), (m1 - 0.2, ql["pre"]),
                    (m1, ql["grip"])])

    # right hand: already on the tab; tears right to left at a steady pace, lets the strip fall, far panel
    tab = np.array([-W / 2 - bag.s_hold, Lb + w / 2, 0.0])
    lead, away = vec("tab", "lead"), vec("tab", "away")
    pf0, pf1 = T["peel_front"]
    release = float(T["release"])

    def tear_point(t):
        k = _ramp(t, e0, pf0 + 0.3)
        P = (1 - k) * tab + k * (bag.front_point(bag.peel_front(t)) + lead)
        return P + away * _ramp(t, pf1 - 0.1, release - 0.05)

    r = Track()
    r.add(0.0, tcp("right", tab, "tab"))
    r.hold(e0)
    for t in np.arange(e0 + 1 / 48, release + 1e-9, 1 / 48):
        r.add(t, tcp("right", tear_point(t), "tab"), ease=False)
    far_edge = np.array([*grips["far"]["at"], gap])
    r.hold(release + 0.15)
    r.add(f1 - 0.3, tcp("right", far_edge + vec("far", "approach"), "far"))
    r.add(f1, tcp("right", far_edge, "far"))
    r.hold(o0)
    r.add(o1, tcp("right", far_edge + vec("far", "pull"), "far"))
    r.hold(T["duration"])
    qr = q["right"]
    rh = HandTrack([(0.0, qr["grip"]), (release - 0.08, qr["grip"]), (release + 0.12, qr["open"]),
                    (f1 - 0.6, qr["open"]), (f1 - 0.3, qr["pre"]), (f1 - 0.15, qr["pre"]), (f1, qr["grip"])])
    return dict(left=lt, right=r, left_hand=lh, right_hand=rh, motion=motion, release=release, let_go=let_go,
                open_start=o0, front_edge=far_edge, back_edge=near_edge, side=side)


def resolve_contacts(kin, solids, shirt_solid, film: dict, shirt: np.ndarray, offset: float, tris: dict):
    """Push the film out of the T-shirt and out of every robot solid (the film wraps around the fingers). A film
    point still caught between two touching solids then moves along the film normal to the nearest free spot."""
    from demos.household.courier_bag.export_replay import _vertex_normals

    posed = [kin.solid_pose(s) for s in solids.solids]
    shirt_solid.update(shirt)
    for key in ("front", "back"):
        _, film[key] = shirt_solid.query(film[key], offset=0.0012)
    for _ in range(4):
        for k, (R, p) in enumerate(posed):
            for key in ("front", "back", "strip"):
                _, film[key] = solids.query(k, R, p, film[key], offset=offset)

    def inside(points):
        depth = np.zeros(len(points))
        for k, (R, p) in enumerate(posed):
            depth = np.maximum(depth, solids.query(k, R, p, points)[0])
        return depth

    steps = np.r_[0.0, np.repeat(np.arange(1, 61) * 0.0005, 2) * np.tile([1.0, -1.0], 60)]
    for key in ("front", "back", "strip"):
        caught = np.flatnonzero(inside(film[key]) > 1e-5)
        if len(caught) == 0:
            continue
        normal = _vertex_normals(film[key], tris[key])[caught]
        trial = film[key][caught][:, None, :] + steps[None, :, None] * normal[:, None, :]
        free = inside(trial.reshape(-1, 3)).reshape(len(caught), len(steps)) <= 1e-5
        first = free.argmax(axis=1)
        step = np.where(free.any(axis=1), steps[first] + np.sign(steps[first]) * offset, 0.0)
        film[key][caught] += step[:, None] * normal
    return film, posed


def measure(kin, solids, posed, shirt_solid, film: dict, shirt: np.ndarray, table: dict) -> dict:
    """Worst penetration (m) per object pair this frame."""
    out = {}

    def put(pair, value, where=""):
        if float(value) > out.get(pair, (0.0, ""))[0]:
            out[pair] = (float(value), where)

    group = lambda s: f"{s.side} {s.kind}" if s.kind != "base" else "carrier"  # noqa: E731
    lo, hi = np.asarray(table["lo"]), np.asarray(table["hi"])
    world = []
    for k, (s, (R, p)) in enumerate(zip(solids.solids, posed)):
        V = s.vertices @ R.T + p
        world.append(V)
        for key, label in (("front", "bag"), ("back", "bag"), ("strip", "strip")):
            put((group(s), label), solids.query(k, R, p, film[key])[0].max(), s.name)
        put((group(s), "T-shirt"), solids.query(k, R, p, shirt)[0].max(), s.name)
        if s.kind != "base":
            inside = (V[:, 0] > lo[0]) & (V[:, 0] < hi[0]) & (V[:, 1] > lo[1]) & (V[:, 1] < hi[1])
            if inside.any():
                put((group(s), "table"), max(0.0, -V[inside, 2].min()), s.name)
    # left side against right side, and both against the carrier base
    for a, sa in enumerate(solids.solids):
        for b, sb in enumerate(solids.solids):
            across = {sa.side, sb.side} == {"left", "right"}
            on_base = sb.kind == "base" and sa.kind != "base" and not re.search(r"link[01]$", sa.name)
            if across or on_base:
                Ra, pa = posed[b]
                sample = world[a][:: max(1, len(world[a]) // 600)]
                put((group(sa), group(sb)), solids.query(b, Ra, pa, sample)[0].max(), f"{sa.name} in {sb.name}")
    for key, label in (("front", "bag"), ("back", "bag")):
        put(("T-shirt", label), shirt_solid.query(film[key])[0].max())
    for key, label in (("front", "bag"), ("back", "bag"), ("strip", "strip")):
        put((label, "table"), max(0.0, -film[key][:, 2].min()))
    put(("T-shirt", "table"), max(0.0, -shirt[:, 2].min()))
    return out


def animate(cfg: dict, frames: int | None = None) -> dict:
    """Pose the robot and the bag for every shot frame, resolve and measure contacts."""
    from .previz_contact import ShirtSolid, Solids

    timing = dict(cfg["timing"])
    timing["peel_front"] = tuple(timing["peel_front"])
    timing["tab"] = (0.0, 0.0)  # the right hand pinches the tab from the first frame
    cfg = dict(cfg, timing=timing)
    fps = float(timing["fps"])
    n = int(round(timing["duration"] * fps)) if frames is None else int(frames)
    cell = Workcell(cfg["robot"])
    bag = Bag(cfg["bag"], timing)
    sb = storyboard(cell, bag, cfg)
    motion = sb["motion"]
    kin = cell.kin
    solids = Solids(kin.solids())
    shirt_solid = ShirtSolid(bag.shirt_faces)
    parts = kin.all_visual_parts
    poses = np.zeros((n, len(parts), 4, 4), np.float32)
    out = {key: [] for key in ("front", "back", "strip", "dash", "shirt")}
    errors, joints, worst = [], [], {}
    drop = cfg["strip_drop"]
    u = bag.s / bag.L
    landed = np.c_[drop["start"][0] + drop["run"][0] * u,
                   drop["start"][1] + drop["run"][1] * u + 0.018 * np.sin(2.4 * np.pi * u),
                   0.0014 + 0.006 * _smooth(1 - bag.s / 0.02) + 0.012 * _smooth((u - 0.88) / 0.12)]
    table = cfg["table"]
    centre, size = np.asarray(table["center"], float), np.asarray(table["size"], float)
    footprint = dict(lo=centre[:2] - size[:2] / 2, hi=centre[:2] + size[:2] / 2)
    offset = float(cfg["contact_offset"])
    tris = dict(front=bag.panel_tris, back=bag.panel_tris, strip=bag.strip_tris)
    started = time.perf_counter()
    hold_q = cell.q["left"]["grip"]
    for f in range(n):
        t = f / fps
        lt, rt = sb["left"](t), sb["right"](t)
        errors.append(cell.pose(t, lt, rt, sb["left_hand"](t), sb["right_hand"](t)))
        joints.append(np.r_[cell.ql, cell.qr])
        for k, part in enumerate(parts):
            pos, quat = kin.visual_pose(part)
            poses[f, k, :3, :3] = Rotation.from_quat(quat).as_matrix()
            poses[f, k, :3, 3] = pos
            poses[f, k, 3, 3] = 1.0
        # strip: in the bag frame while attached, in the world once it hangs and falls
        R_right = Rotation.from_quat(rt[3:])
        if t < sb["release"]:
            c, hint = strip_world(bag, motion, t, cell.grip_point("right", rt), R_right)
        else:
            rel = sb["release"]
            Rr = Rotation.from_quat(sb["right"](rel)[3:])
            c0, h0 = strip_world(bag, motion, rel, cell.grip_point("right", sb["right"](rel)), Rr)
            fall = np.clip((t - rel) / 0.45, 0, 1) ** 2
            flat = np.c_[-np.gradient(landed[:, 1]), np.gradient(landed[:, 0]), np.zeros(len(bag.s))]
            c, hint = (1 - fall) * c0 + fall * landed, (1 - fall) * h0 + fall * _unit(flat)
        strip_pts, dashes = bag.strip_mesh(c, hint)
        # panels in the bag frame
        hang, lam = 1.0, 0.5
        gape = 0.004 * _ramp(t, timing["peel_front"][1] - 0.4, timing["peel_front"][1] + 0.2)
        squeeze = None
        if t <= sb["let_go"] + 0.1:
            amount = 1 - _ramp(t, sb["let_go"], sb["let_go"] + 0.1)
            half = 0.5 * abs(cell.grip_gap["left"][0]) - float(cfg["pad_half_thickness"]) - offset
            squeeze = (sb["side"][:2], sb["side"][2], half, amount * hand_closed(sb["left_hand"](t), hold_q))
        front_pull = back_pull = None
        if t >= sb["open_start"]:
            R, o = motion.rigid(t)
            moved_front = cell.grip_point("right", rt) - R.apply(sb["front_edge"]) - o
            moved_back = cell.grip_point("left", lt) - R.apply(sb["back_edge"]) - o
            front_pull = (sb["front_edge"][0], R.inv().apply(moved_front), 0.16)
            back_pull = (sb["back_edge"][0], R.inv().apply(moved_back), 0.16)
        fr, bk = bag.panels(lam, hang, gape, squeeze, front_pull, back_pull)
        film = dict(front=motion.place(fr, t), back=motion.place(bk, t), strip=strip_pts)
        shirt = motion.place(bag.shirt(lam, hang), t, clamp=0.0012)
        film, posed = resolve_contacts(kin, solids, shirt_solid, film, shirt, offset, tris)
        for pair, (depth, where) in measure(kin, solids, posed, shirt_solid, film, shirt, footprint).items():
            if depth > worst.get(pair, (0.0, 0.0, ""))[0]:
                worst[pair] = (depth, t, where)
        out["front"].append(film["front"])
        out["back"].append(film["back"])
        out["strip"].append(film["strip"])
        out["dash"].append(dashes)
        out["shirt"].append(shirt)
    errors = np.asarray(errors)
    speed = np.abs(np.diff(joints, axis=0)).max(axis=0) * fps
    limit = np.tile(FR3_SPEED_LIMITS, 2)
    over = [f"{'left' if k < 7 else 'right'} j{k % 7 + 1} {speed[k]:.2f}" for k in np.flatnonzero(speed > limit)]
    print(f"posed {n} frames in {time.perf_counter() - started:.1f} s; max TCP error left "
          f"{errors[:, 0].max() * 1000:.2f} mm, right {errors[:, 1].max() * 1000:.2f} mm; reseeded IK "
          f"{cell.reseeded}; peak joint speed (rad/s) left {np.round(speed[:7], 2)} right {np.round(speed[7:], 2)}; "
          f"over the FR3 limits: {over or 'none'}", flush=True)
    report = {f"{a} / {b}": dict(depth_mm=round(d * 1000, 2), t_s=round(t, 2), where=where)
              for (a, b), (d, t, where) in sorted(worst.items(), key=lambda item: -item[1][0])}
    for pair, value in report.items():
        print(f"  worst penetration {pair}: {value['depth_mm']:.2f} mm at {value['t_s']:.2f} s ({value['where']})",
              flush=True)
    return dict(fps=fps, n=n, parts=parts, poses=poses, bag=bag, errors=errors, penetration=report,
                joint_speed=dict(left=np.round(speed[:7], 2).tolist(), right=np.round(speed[7:], 2).tolist(),
                                 limit=FR3_SPEED_LIMITS.tolist(), over=over),
                **{key: np.asarray(value) for key, value in out.items()})


def hand_closed(q, grip_q):
    """How closed a hand is towards its grip profile (0 open .. 1 gripping)."""
    return float(np.clip(1 - np.abs(q - grip_q).max() / 1.2, 0, 1))


def strip_world(bag: Bag, motion: HeldBag, t, P, R_hand):
    """The strip's world centreline and width directions; P and R_hand are the right grip point and rotation."""
    R, o = motion.rigid(t)
    pad_axis = R.inv().apply(R_hand.apply([1.0, 0.0, 0.0]))
    c, hint, part = bag.strip_local(t, R.inv().apply(P - o), pad_axis)
    pinched = t >= bag.timing["tab"][1] - 0.15
    attached = ~part & ((bag.s >= bag.s_hold) | (not pinched))
    c_world = R.apply(c) + o
    c_world[attached] = motion.place(c[attached], t)
    hint[attached] = motion.place(c[attached] + 0.001 * hint[attached], t) - c_world[attached]
    hint[~attached] = R.apply(hint[~attached])
    # once the front reaches the far seam, the strip swings down under the hand, square to the pads
    a = bag.timing["peel_front"][1]
    if t > a and part.any():
        span = max(bag.L - bag.s_hold, 1e-6)
        frac = 1 - (bag.s[part] - bag.s_hold) / span
        axis = R_hand.apply([1.0, 0.0, 0.0])
        side = _unit(np.cross(axis, [0.0, 0.0, 1.0]))
        out = -axis  # away from the bag, on the far side where the hand is
        hang = bag._bezier(P + 0.2 * np.array([0, 0, -1.0]) + 0.07 * out, P + np.array([0, 0, -0.14]) + 0.07 * out,
                           P + np.array([0, 0, -0.08]) + 0.02 * out, P)
        beta = _ramp(t, a, a + 0.45)
        c_world[part] = (1 - beta) * c_world[part] + beta * bag._along(hang, frac)
        hint[part] = (1 - beta) * hint[part] + beta * side
    # the tab beyond the pinch, in the pinch plane
    tip = bag.s < bag.s_hold
    held = np.flatnonzero(bag.s >= bag.s_hold)
    axis = R_hand.apply([1.0, 0.0, 0.0])
    out = c_world[held[0]] - c_world[held[min(6, len(held) - 1)]]
    out = _unit(out - np.dot(out, axis) * axis)
    if pinched:
        c_world[tip] = P + (bag.s_hold - bag.s[tip])[:, None] * out
    return c_world, hint


# ---------------------------------------------------------------- USD and render


def write_stage(cfg: dict, anim: dict, path: Path) -> None:
    import trimesh
    from pxr import Gf, Usd, UsdGeom

    from demos.household.courier_bag.export_replay import _material, _mesh, _points, _vertex_normals, _xform_samples

    n, fps = anim["n"], anim["fps"]
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n - 1)

    for name, cam in cfg["cameras"].items():
        camera = UsdGeom.Camera.Define(stage, f"/World/{name.capitalize()}Camera")
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateVerticalApertureAttr(20.25)
        camera.CreateFocalLengthAttr(float(cam["focal_length_mm"]))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cam["position"]), Gf.Vec3d(*cam["target"]), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(view.GetInverse())

    col = cfg["colors"]
    clay = {k: _material(stage, f"Clay_{k}", color=v, roughness=0.62) for k, v in col.items()}
    # floor, table and legs
    floor_z = -float(cfg["table"]["height"])
    floor = np.array([[-3.0, -3.0, floor_z], [4.0, -3.0, floor_z], [4.0, 3.0, floor_z], [-3.0, 3.0, floor_z]])
    _mesh(stage, "/World/Floor", np.array([[0, 1, 2], [0, 2, 3]]), clay["floor"], floor)
    centre, size = np.asarray(cfg["table"]["center"], float), np.asarray(cfg["table"]["size"], float)
    top = trimesh.creation.box(extents=size)
    _mesh(stage, "/World/Table/top", top.faces, clay["table"], top.vertices + centre)
    leg_h = centre[2] - size[2] / 2 - floor_z
    for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        leg = trimesh.creation.box(extents=(0.05, 0.05, leg_h))
        at = centre + np.array([sx * (size[0] / 2 - 0.06), sy * (size[1] / 2 - 0.06), 0.0])
        at[2] = floor_z + leg_h / 2
        _mesh(stage, f"/World/Table/leg{i}", leg.faces, clay["table"], leg.vertices + at)

    # bag
    bag = anim["bag"]
    meshes = dict(shirt=_mesh(stage, "/World/Bag/shirt", bag.shirt_faces, clay["shirt"]),
                  front=_mesh(stage, "/World/Bag/front", bag.panel_tris, clay["bag"]),
                  back=_mesh(stage, "/World/Bag/back", bag.panel_tris[:, ::-1], clay["bag"]),
                  strip=_mesh(stage, "/World/Bag/strip", bag.strip_tris, clay["bag"]),
                  dash=_mesh(stage, "/World/Bag/perforation", bag.dash_tris, clay["perforation"]))
    tris = dict(shirt=bag.shirt_faces, front=bag.panel_tris, back=bag.panel_tris[:, ::-1], strip=bag.strip_tris,
                dash=bag.dash_tris)
    for f in range(n):
        for key, mesh in meshes.items():
            p = anim[key][f]
            _points(mesh, p, _vertex_normals(p, tris[key]), f)

    # robot: rigid parts with per-frame transforms
    for k, part in enumerate(anim["parts"]):
        material = clay["hand"] if "_sharpa/" in part.name else clay["robot"]
        name = part.name.replace("robot/", "").replace("/", "_")
        xf = _xform_samples(stage, f"/World/Robot/{name}", anim["poses"][:, k], range(n))
        _mesh(stage, f"{xf.GetPath()}/mesh", part.faces, material, part.vertices)
    stage.GetRootLayer().Save()


def compose(videos: dict[str, Path], output: Path, ffmpeg: str, captions_dir: Path) -> None:
    """Wide and main side by side, each labelled, with the storyboard beat underneath."""
    captions_dir.mkdir(parents=True, exist_ok=True)
    texts = []
    label = (f"fontfile={FONT}:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.45:boxborderw=6")
    for name, x in (("wide", 14), ("main", 974)):
        file = captions_dir / f"label_{name}.txt"
        file.write_text({"wide": "WIDE: dual FR3 workcell + Sharpa Wave hands",
                         "main": "MAIN CAMERA (planned)"}[name])
        texts.append(f"drawtext=textfile={file}:x={x}:y=12:{label}")
    for i, (a, b, caption) in enumerate(BEATS):
        file = captions_dir / f"beat_{i}.txt"
        file.write_text(f"{a:.1f}-{b:.1f} s   {caption}")
        texts.append(f"drawtext=textfile={file}:x=(w-text_w)/2:y=h-38:{label}:enable='gte(t\\,{a})*lt(t\\,{b})'")
    graph = "[0:v][1:v]hstack=inputs=2[s];[s]" + ",".join(texts) + "[v]"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(videos["wide"]), "-i", str(videos["main"]),
                    "-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(output)], check=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--frames", type=int, help="only the first N shot frames")
    parser.add_argument("--render-frames", help="START:END (inclusive) to render, for checks")
    parser.add_argument("--views", default="wide,main")
    parser.add_argument("--width", type=int, default=960, help="width of one view (16:9)")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--png", action="store_true", help="keep every rendered frame as PNG")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    output = args.out.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    (output / "previz.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    anim = animate(cfg, args.frames)
    stage = output / "previz.usdc"
    write_stage(cfg, anim, stage)
    print(stage, flush=True)
    (output / "penetration.json").write_text(json.dumps(dict(penetration=anim["penetration"],
                                                             joint_speed_rad_s=anim["joint_speed"]), indent=2) + "\n")
    if args.no_render:
        return 0
    from litchisim.render.ovrtx.stage import render_usd
    from litchisim.render.video import _ffmpeg_executable

    start, end = 0, anim["n"] - 1
    if args.render_frames:
        a, b = (int(x) for x in args.render_frames.split(":"))
        start, end = max(start, a), min(end, b)
    height = 2 * round(args.width * 9 / 32)
    videos = {}
    for view in args.views.split(","):
        videos[view] = render_usd(stage, output / f"render_{view}", start=start, end=end, fps=anim["fps"],
                                  resolution=(args.width, height), samples=args.samples, denoise=True,
                                  camera_name=f"{view.capitalize()}Camera", device=args.device,
                                  write_png=args.png)
        print(view, videos[view], flush=True)
    if set(videos) == {"wide", "main"}:
        compose(videos, output / "previz.mp4", _ffmpeg_executable(None), output / "captions")
        print(output / "previz.mp4")
    (output / "run.json").write_text(json.dumps(dict(frames=[start, end], samples=args.samples, width=args.width,
                                                     views=list(videos), penetration=anim["penetration"],
                                                     joint_speed_rad_s=anim["joint_speed"]),
                                                indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
