"""The shot's robot motion on the shared dual-FR3 + Sharpa Wave workcell: the left hand holds the hanging bag by its
left side, the right hand takes the tear tab and peels the top strip off along the perforation, following the tear
front measured on the simulated film, and drops it.

- Every grip is a real pinch (``pinch_geometry``, ``pinch_rotation``): the Sharpa pads meet along an axis close to the
  fingers' direction, so each hand is turned to put that axis along the film's normal (thumb on the robot's side of
  the film) with the hand reaching round a free edge of the film (the side seam, the strip's top edge).
- The left hand pinches the two panels by the side seam (thumb pad on index pad) with the middle finger curled onto
  the far face 5 cm below, and closes on the bag in the preroll.
- Before the tab is taken the robot looks at the bag (``replan``): the bag's line frame (a rigid fit of the body's top
  band) and the middle of the tab's patch; the right hand, waiting above the tab, comes down onto it, closes and eases
  the strip a little slack.
- The tear (``Peel``): every shot frame the right arm is posed (``pose_right``) at the measured front plus the torn
  length along the peel direction, through a speed-capped critically damped filter; when the strip is free the hand
  opens and backs off.

Frames before 0 are the preroll (unseen). Bag frame: u across (to the robot's left), v up from the bottom seam, n away
from the robot.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from .tools.previz import (FR3_SPEED_LIMITS, HandTrack, Track, Workcell, _ramp, bag_frame, hand_closed,
                           hand_rotation)

ROOT = Path(__file__).resolve().parents[3]
CLOSED = 0.98     # a hand at least this close to its grip profile holds what is between its pads
PHASES = ("nominal", "line", "press", "side", "tab")


def pinch_geometry(kin, solids, side: str, hand_q, other_q, flat: bool = False):
    """A hand's pinch in its TCP frame, from its collision meshes at a hand posture: the squeeze axis ``s`` (thumb pad
    towards index pad, along which the pads meet) and the pinch point ``p0`` at the pads' closest approach, or for a
    ``flat`` pinch averaged over the patch where they face each other within 0.6 mm of it; the gap; and the direction ``g`` in the film plane (through p0, normal to s) towards the hand parts that cross
    that plane (palm, ring, pinky), with ``reach``: the film must end (a free edge) less than that far from the pinch
    along g, or those parts would pass through it."""
    if side == "left":
        kin.set_dual_hand_q(hand_q, other_q)
        tcp = kin.left_tcp_pose()
    else:
        kin.set_dual_hand_q(other_q, hand_q)
        tcp = kin.right_tcp_pose()
    to_tcp = Rotation.from_quat(tcp[3:]).inv()
    parts = {}
    for s in solids:
        if s.side != side:
            continue
        Rm, p = kin.solid_pose(s)
        parts[s.name] = to_tcp.apply(np.asarray(s.vertices, float) @ Rm.T + p - tcp[:3])
    thumb = next(v for n, v in parts.items() if "thumb_elastomer" in n)
    index = next(v for n, v in parts.items() if "index_elastomer" in n)
    d, j = cKDTree(index).query(thumb)
    gap = float(d.min())
    # a flat pinch: where the pads face each other within 0.6 mm of their closest approach; else the closest pair
    patch = d < gap + 0.6e-3 if flat else d == gap
    axis = (index[j[patch]] - thumb[patch]).mean(axis=0)
    axis /= np.linalg.norm(axis)
    p0 = 0.5 * (index[j[patch]] + thumb[patch]).mean(axis=0)
    a = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    crossing = []
    for name, v in parts.items():
        rel = v - p0
        near = np.abs(rel @ axis) < 1.5e-3
        planar = np.c_[rel[near] @ a, rel[near] @ b]
        if "thumb_" in name or "index_" in name:  # the pads and their phalanges meet the plane at the pinch only
            planar = planar[np.linalg.norm(planar, axis=1) > 0.015]
        crossing.append(planar)
    crossing = np.concatenate(crossing)
    angles = np.radians(np.arange(0.0, 360.0, 1.0))
    dirs = np.c_[np.cos(angles), np.sin(angles)]
    clearance = (crossing @ dirs.T).min(axis=0)
    k = int(np.argmax(clearance))
    g = dirs[k, 0] * a + dirs[k, 1] * b
    return dict(s=axis, g=g, p0=p0, gap=gap, reach=float(clearance[k]))


def pinch_rotation(geometry: dict, normal, edge) -> Rotation:
    """The TCP rotation that puts a pinch's squeeze axis along ``normal`` (thumb side to index side of the film) and
    its crossing parts towards ``edge`` (in the film plane, towards the free edge the hand reaches round)."""
    def basis(x, y):
        x = np.asarray(x, float) / np.linalg.norm(x)
        y = np.asarray(y, float) - np.dot(y, x) * x
        y /= np.linalg.norm(y)
        return np.column_stack([x, y, np.cross(x, y)])

    return Rotation.from_matrix(basis(normal, edge) @ basis(geometry["s"], geometry["g"]).T)


def storyboard(cell: Workcell, cfg: dict, frames: dict):
    """Both TCP tracks and hand tracks for what is planned ahead: the left hand's press and the right hand hovering
    above the tab (from the approach on, ``Peel`` drives the right arm on the film). ``frames`` maps each phase
    (nominal, line, press, tab) to the (R, o) in which its points and offsets are given: the nominal bag frame, or a
    frame measured on the simulated film."""
    T = cfg["timing"]
    grips = cfg["grips"]
    vec = lambda grip, key: np.asarray(grips[grip][key], float)  # noqa: E731
    start, end = float(T["start"]), float(T["duration"])

    def world(phase, point):
        R, o = frames[phase]
        return R.apply(point) + o

    if "side" in grips:  # left hand: the side hold (a pinch by the side seam), closed as the preroll starts
        R_side = frames["side"][0] * pinch_rotation(cell.pinch[("left", "side")], grips["side"]["normal"],
                                                    grips["side"]["edge"])
        at = world("side", vec("side", "at"))
        lt = Track().add(start, np.r_[at - R_side.apply(cell.pinch[("left", "side")]["p0"]), R_side.as_quat()]).hold(end)
        c0, c1 = T["preroll"]["left_close"]
        lh = HandTrack([(start, cell.q["left"]["side_open"]), (c0, cell.q["left"]["side_open"]), (c1, cell.q["left"]["side"])])
        return dict(left=lt, right=_right_hover(cell, cfg, frames, world, vec, start, end), left_hand=lh,
                    right_hand=HandTrack([(start, cell.q["right"]["pre"])]))
    # left hand: flat, palm down, above the press point; after the robot has measured the bag's top surface there it
    # comes down until its lowest point is depth_m into it, and holds
    R_press = frames["press"][0] * hand_rotation(grips["press"]["fingers"], grips["press"]["palm"])
    n = frames["press"][0].apply([0.0, 0.0, 1.0])
    low = cell.press_low(R_press, n)  # the hand's lowest point below the TCP, along n

    def press_tcp(height):
        return np.r_[world("press", np.r_[vec("press", "at"), 0.0]) + n * (height - low), R_press.as_quat()]

    p0, p1 = T["preroll"]["press"]
    lt = Track().add(start, press_tcp(float(grips["press"]["above_m"]))).hold(p0)
    lt.add(p1, press_tcp(-float(grips["press"]["depth_m"]))).hold(end)
    lh = HandTrack([(start, cell.q["left"]["open"])])

    return dict(left=lt, right=_right_hover(cell, cfg, frames, world, vec, start, end), left_hand=lh,
                right_hand=HandTrack([(start, cell.q["right"]["pre"])]))


def _right_hover(cell, cfg, frames, world, vec, start, end):
    """The right hand, half open, hovering off the tab until the closed-loop approach (Peel) takes over."""
    R_tab = frames["tab"][0] * cell.tab_rot
    hover = world("tab", np.r_[vec("tab", "at"), 0.0]) + frames["tab"][0].apply(vec("tab", "hover"))
    return Track().add(start, np.r_[hover - R_tab.apply(cell.pinch[("right", "grip")]["p0"]), R_tab.as_quat()]).hold(end)


class Peel:
    """The right hand's tear, aimed every shot frame at the tear front measured on the simulated film.

    The front is the furthest column along the line whose ties have broken in both layers; ``s`` is its advance from
    the pre-torn end. The hand holds the strip's end taut from the front: it sits at the front's film position plus the
    torn length (``s`` plus the tab's starting reach) along the peel direction ``dir`` (in the measured line frame:
    along the line, up, away: the strip folds back over itself at the front, so its ties load one at a time), plus a
    lead ``ahead_m`` that keeps the strip pulling. The commanded advance follows the measured one through a critically
    damped filter (``omega``) capped at ``speed``, so the hand starts and stops gently and waits when the tear lags;
    over the first ``lift_m`` the direction turns from ``lift_dir`` (the tab lifts out of the bag's plane) to ``dir``,
    and the wrist rolls by up to ``roll_deg`` about the line. The target never moves faster than ``max_speed`` and the
    arm never faster than 85 % of the FR3 joint limits (``Choreography.pose_right``). When the strip comes free the
    hand opens (``open_s``) and backs off (``retreat``) and the strip falls."""

    def __init__(self, chor, spec, pattern, film0, rest=None, tris=None):
        cfg = chor.cfg["grips"]["tab"]["peel"]
        self.pattern, self.rest, self.tris, self.below = pattern, rest, tris, spec.edge_below_m
        T = chor.cfg["timing"]
        self.approach = tuple(float(x) for x in T["approach"])
        self.close = tuple(float(x) for x in T["close"])
        self.hover = np.asarray(chor.cfg["grips"]["tab"]["hover"], float)
        self.via = np.asarray(chor.cfg["grips"]["tab"].get("via", (0.0, 0.0, 0.0)), float)
        self.via_k = float(chor.cfg["grips"]["tab"].get("via_k", 0.0))
        self.turn_rate = np.radians(float(chor.cfg["grips"]["tab"].get("turn_deg_s", 60.0)))
        self.held_tab, self.R_tab = None, None
        self.chor, self.fps = chor, chor.fps
        self.dir = np.asarray(cfg["dir"], float) / np.linalg.norm(cfg["dir"])
        self.ahead, self.speed, self.omega = float(cfg["ahead_m"]), float(cfg["speed"]), float(cfg["omega"])
        self.lift, self.roll = float(cfg["lift_m"]), np.radians(float(cfg["roll_deg"]))
        self.open_s, self.drop = float(cfg["open_s"]), np.asarray(cfg["drop"], float)
        self.max_speed = float(cfg.get("max_speed", 0.25))
        self.lift_off = np.asarray(cfg.get("lift_off", (0.0, 0.0, 0.0)), float)  # first lifted off the bag face
        self.lift_s = float(cfg.get("lift_s", 0.5))
        self.lift_dir = np.asarray(cfg.get("lift_dir", (0.0, 0.3, 0.95)), float)
        self.lift_dir /= np.linalg.norm(self.lift_dir)
        self.t0 = float(chor.cfg["timing"]["tear"][0])
        g = pattern
        self.cols, self.layer = g["tie_cols"], g["tie_layer"]
        self.lo = {layer: g["lines"][layer][0] for layer in ("F", "B")}
        uv = g["uv"]
        self.u_line = uv[self.lo["B"], 0]
        self.u0 = float(self.u_line[int(self.cols.min())])
        self.span = float(self.u_line[-1] - self.u0)
        self.s_cmd = self.v_cmd = 0.0
        self.target = None
        self.free_t = None
        self.drop_from = None
        self.reach0 = None
        self.log = []

    def front(self, damage):
        """The measured advance s (m) and the line column of the front: the furthest column whose ties have broken in
        both layers, counted from the tab along the line (up to two stray columns may still hold behind it)."""
        col, missing = int(self.cols.min()) - 1, 0
        for c in np.unique(self.cols):
            if (damage[self.cols == c] >= 1.0).all():
                col = int(c)
            else:
                missing += 1
                if missing > 2:
                    break
        return max(0.0, float(self.u_line[max(col, 0)] - self.u0)) if col >= self.cols.min() else 0.0, col

    def _smoothed(self, target, dt):
        if self.target is None:
            self.target = target
        else:  # smoothed, and never faster than max_speed in the world
            step = 0.5 * (target - self.target)
            norm = float(np.linalg.norm(step))
            cap = self.max_speed * dt
            self.target = self.target + (step * (cap / norm) if norm > cap else step)
        return self.target

    def _pose(self, frame, P, R, hand):
        chor = self.chor
        chor.pose_right(frame + 1, np.r_[P - R.apply(chor.cell.pinch[("right", "grip")]["p0"]), R.as_quat()], hand)

    def step(self, frame, film, damage):
        """Pose the right arm for shot frame ``frame + 1`` from the film now (shot frame ``frame``)."""
        chor = self.chor
        t = frame / self.fps
        dt = 1.0 / self.fps
        q = chor.cell.q["right"]
        if t + dt < self.approach[0]:
            return
        if t + dt <= self.close[1]:  # the closed-loop approach: re-aim at the tab on the film every frame, then close
            g = self.pattern
            frames = chor.measure("tab", film, self.rest, g["uv"], g["piece"], self.tris, self.below)
            chor.frames.update(frames)
            R_tab = frames["tab"][0] * chor.cell.tab_rot
            if self.R_tab is not None:  # the hand turns towards the measured tab at most turn_rate
                delta = (R_tab * self.R_tab.inv()).as_rotvec()
                angle = float(np.linalg.norm(delta))
                cap = self.turn_rate * dt
                if angle > cap:
                    R_tab = Rotation.from_rotvec(delta * (cap / angle)) * self.R_tab
            at = np.r_[chor.cfg["grips"]["tab"]["at"], 0.0]
            tab = frames["tab"][0].apply(at) + frames["tab"][1]
            k = float(np.clip((t + dt - self.approach[0]) / (self.approach[1] - self.approach[0]), 0.0, 1.0))
            if self.via_k > 0.0:  # down beside the tab's edge first, then the last stretch in under it
                if k < self.via_k:
                    a = _smooth01(k / self.via_k)
                    off = (1.0 - a) * self.hover + a * self.via
                else:
                    off = (1.0 - _smooth01((k - self.via_k) / (1.0 - self.via_k))) * self.via
            else:
                off = self.hover * (1.0 - _smooth01(k))
            P = self._smoothed(tab + frames["tab"][0].apply(off), dt)
            c = _smooth01((t + dt - self.close[0]) / (self.close[1] - self.close[0]))
            self.held_tab, self.R_tab = P, R_tab
            self._pose(frame, P, R_tab, (1.0 - c) * q["pre"] + c * q["grip"])
            self.log.append((frame, "approach", round(float(np.linalg.norm(P - tab)) * 1000, 1)))
            return
        R_l = chor.frames["line"][0]
        s_m, col = self.front(damage)
        all_free = bool((damage >= 1.0).all())
        if all_free and self.free_t is None:
            self.free_t = t
        lo = self.lo["B"][max(col + 1, int(self.cols.min()))] if col < self.lo["B"].size - 1 else self.lo["B"][-1]
        F = film[lo]  # the front: the first line node still held
        if self.reach0 is None:
            self.reach0 = float(np.linalg.norm(self.held_tab - F))
        goal = min(s_m + self.ahead, self.span + self.ahead) if self.free_t is None else self.s_cmd
        # critically damped approach of the commanded advance, speed-capped
        acc = self.omega ** 2 * (goal - self.s_cmd) - 2.0 * self.omega * self.v_cmd
        self.v_cmd = float(np.clip(self.v_cmd + acc * dt, 0.0, self.speed))
        self.s_cmd += self.v_cmd * dt
        k = _smooth01(self.s_cmd / self.lift)
        d = (1.0 - k) * self.lift_dir + k * self.dir
        d /= np.linalg.norm(d)
        lead = max(self.s_cmd - s_m, 0.0)
        target = F + R_l.apply(np.array([lead, 0.0, 0.0]) + d * (self.reach0 + self.s_cmd))
        w = _smooth01((t + dt - self.close[1]) / 0.4)  # from the pinch into the peel
        target = (1.0 - w) * self.held_tab + w * target
        target = target + R_l.apply(self.lift_off) * _smooth01((t + dt - self.close[1]) / self.lift_s)
        roll = self.roll * _smooth01(self.s_cmd / max(self.span, 1e-6))
        R = R_l * Rotation.from_rotvec([roll, 0.0, 0.0]) * (R_l.inv() * self.R_tab)
        hand = q["grip"]
        if self.free_t is not None:  # the strip is off: carry it aside, then let it go
            if self.drop_from is None:
                self.drop_from = self.target.copy()
            k = _smooth01((t - self.free_t) / 0.6)
            target = self.drop_from + R_l.apply(self.drop) * k
            c = _smooth01((t - self.free_t - 0.6) / self.open_s)
            hand = (1.0 - c) * q["grip"] + c * q["open"]
        self._pose(frame, self._smoothed(target, dt), R, hand)
        self.log.append((frame, round(s_m, 4), round(self.s_cmd, 4), col))


def _smooth01(x):
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


class Blend:
    """A TCP track switching from ``old`` to ``new`` over [t0, t0 + span] (minimum jerk, slerp)."""

    def __init__(self, old, new, t0: float, span: float):
        self.old, self.new, self.t0, self.span = old, new, float(t0), float(span)

    def __call__(self, t):
        if t <= self.t0:
            return self.old(t)
        if t >= self.t0 + self.span:
            return self.new(t)
        a, b = self.old(t), self.new(t)
        u = _ramp(t, self.t0, self.t0 + self.span)
        rot = Slerp([0.0, 1.0], Rotation.from_quat(np.stack([a[3:], b[3:]])))(u)
        return np.r_[a[:3] + u * (b[:3] - a[:3]), rot.as_quat()]


@dataclass
class Grip:
    """A hand closed on the film from shot time t_on to t_off (s). ``pads``: solid indices, the thumb's first.
    kind: "hold" (the left hand's side hold: thumb, index and middle pads), "pinch" (the right hand on the tab) or
    "edge" (a panel's top edge between thumb and index)."""
    side: str
    t_on: float
    t_off: float
    pads: tuple
    kind: str


class Choreography:
    """Per-frame workcell poses for frames -preroll .. n-1: collision solids, visual parts, joints, grips; re-planned
    on the simulated film as the shot goes (``replan``)."""

    def __init__(self, cfg: dict, spec):
        started = time.perf_counter()
        robot = dict(cfg["robot"])
        for key in ("carrier_mjcf", "sharpa_mjcf", "fr3_visual_mesh_dir"):
            path = Path(robot[key]).expanduser()
            robot[key] = str(path if path.is_absolute() else ROOT / path)
        side_joints = robot.pop("side_joints")
        side_open_joints = robot.pop("side_open_joints")
        tab_joints = robot.pop("tab_joints", None)
        tab_hand = robot.pop("tab_hand", None)
        self.cell = cell = Workcell(robot)
        kin = cell.kin
        # the side hold: the grip posture with the fingers a little open, over the T-shirt's flap
        q_side = cell.q["left"]["grip"].copy()
        for name, value in side_joints.items():
            q_side[kin._hand_qadr[name]] = float(value)
        cell.q["left"]["side"] = q_side
        q_side_open = q_side.copy()  # the side posture before it closes on the bag (the preroll's first frames)
        for name, value in side_open_joints.items():
            q_side_open[kin._hand_qadr[name]] = float(value)
        cell.q["left"]["side_open"] = q_side_open
        if tab_hand:  # the right hand's tab pinch: the other fingers curled out of the way; before it closes the
            # thumb is swung open (left-model values and offsets, mirrored)
            q_grip = cell.q["left"]["grip"].copy()
            for name, value in tab_hand["curl"].items():
                q_grip[kin._hand_qadr[name]] = float(value)
            q_pre = q_grip.copy()
            for name, delta in tab_hand["open"].items():
                q_pre[kin._hand_qadr[name]] += float(delta)
            cell.q["right"]["grip"], cell.q["right"]["pre"] = kin.mirror_q(q_grip), kin.mirror_q(q_pre)
        if tab_joints:  # the right hand's tab pinch: thumb and index pads flat on each other (left-model values)
            q_tab = cell.q["left"]["grip"].copy()
            for name, value in tab_joints.items():
                q_tab[kin._hand_qadr[name]] = float(value)
            cell.q["right"]["grip"] = kin.mirror_q(q_tab)
            q_pre = q_tab.copy()  # about to pinch: the same shape with the thumb swung open
            q_pre[kin._hand_qadr["left_thumb_CMC_FE"]] -= 0.4
            q_pre[kin._hand_qadr["left_thumb_MCP_FE"]] -= 0.3
            cell.q["right"]["pre"] = kin.mirror_q(q_pre)
        kin.set_dual_arm_q(kin.default_left_q, kin.default_right_q)
        hand_solids = [s for s in kin.solids() if s.kind == "hand"]
        cell.pinch = {(side, name): pinch_geometry(kin, hand_solids, side, cell.q[side][name],
                                                   cell.q["right" if side == "left" else "left"]["open"],
                                                   flat=side == "right" and bool(tab_joints))
                      for side, name in (("left", "side"), ("left", "grip"), ("right", "grip"))}
        tab = cfg["grips"]["tab"]
        cell.tab_rot = pinch_rotation(cell.pinch[("right", "grip")], tab["normal"], tab["edge"])

        def press_low(R, n):
            kin.set_dual_hand_q(cell.q["left"]["open"], cell.q["right"]["open"])
            tcp = kin.left_tcp_pose()
            to_tcp = Rotation.from_quat(tcp[3:]).inv()
            low = 0.0
            for s in hand_solids:
                if s.side == "left":
                    Rm, p = kin.solid_pose(s)
                    local = to_tcp.apply(np.asarray(s.vertices, float) @ Rm.T + p - tcp[:3])
                    low = min(low, float((R.apply(local) @ n).min()))
            return low

        cell.press_low = press_low
        timing = dict(cfg["timing"])
        self.fps = fps = float(timing["fps"])
        self.n = n = int(round(timing["duration"] * fps))
        self.preroll = P = int(spec.preroll_frames)
        timing["start"] = -P / fps
        self.cfg = dict(cfg, timing=timing)
        self.blend_s = float(cfg["held"]["blend_s"])
        self.tear = tuple(float(x) for x in timing["tear"])
        self.R = bag_frame(cfg["held"].get("u_axis", (0, 1, 0)), cfg["held"].get("v_axis", (0, 0, 1)))
        self.o = np.asarray(cfg["held"]["origin"], float)
        self.frames = {phase: (self.R, self.o) for phase in PHASES}
        reach = np.asarray(cfg["grips"]["tab"]["reach"], float)  # the nominal tab frame: y along the reach, z along n
        R_tab0 = self.R * Rotation.from_matrix(np.column_stack([np.cross(reach, [0.0, 0.0, 1.0]), reach, [0.0, 0.0, 1.0]]))
        self.frames["tab"] = (R_tab0, self.o + self.R.apply(np.r_[cfg["grips"]["tab"]["at"], 0.0])
                              - R_tab0.apply(np.r_[cfg["grips"]["tab"]["at"], 0.0]))
        self.solids = [s for s in kin.solids() if s.kind == "hand"]
        self.parts = kin.all_visual_parts
        frames = P + n
        self.t = (np.arange(frames) - P) / fps
        self.solid_q = np.zeros((frames, len(self.solids), 7), np.float32)
        self.visual = np.zeros((frames, len(self.parts), 4, 4), np.float32)
        self.joints = np.zeros((frames, 14))
        self.closed = np.zeros((frames, 2))
        self.tcp = np.zeros((frames, 2, 7))
        self.errors = np.zeros((frames, 2))
        self.tracks = storyboard(cell, self.cfg, self.frames)
        self.replans = []
        self.unreached = []
        self._pose(0)
        self.grips = self._grips()
        # where the left hand holds the bag's side (bag frame u, v): its pads at the first frame
        holding = [g for g in self.grips if g.kind == "hold"]
        self.holds = [tuple(c[:2]) for c in self.pad_centres(0, holding)] if holding else []
        self.build_s = time.perf_counter() - started

    # ------------------------------------------------------------ posing
    def _pose(self, first: int) -> None:
        """IK both arms for frames first.. from the current tracks, starting from the joints of frame first - 1."""
        cell, kin, tr = self.cell, self.cell.kin, self.tracks
        cell.reseed_budget = 1  # one random-restart round per (re)plan, then failing frames hold the arm
        if first > 0:
            cell.ql, cell.qr = self.joints[first - 1, :7].copy(), self.joints[first - 1, 7:].copy()
        for f in range(first, len(self.t)):
            ts = self.t[f]
            lt, rt = tr["left"](ts), tr["right"](ts)
            lq, rq = tr["left_hand"](ts), tr["right_hand"](ts)
            try:
                self.errors[f] = cell.pose(ts, lt, rt, lq, rq)
            except RuntimeError as error:  # out of reach: the arm stops there
                self.unreached.append((round(float(ts), 2), str(error).split(" arm")[0]))
                cell.kin.set_dual_arm_q(cell.ql, cell.qr)
                cell.kin.set_dual_hand_q(lq, rq)
                self.errors[f] = 0.0
            self.joints[f] = np.r_[cell.ql, cell.qr]
            self.closed[f] = (max(hand_closed(lq, cell.q["left"]["grip"]), hand_closed(lq, cell.q["left"]["side"])),
                              hand_closed(rq, cell.q["right"]["grip"]))
            self.tcp[f] = lt, rt
            for k, s in enumerate(self.solids):
                Rm, p = kin.solid_pose(s)
                self.solid_q[f, k, :3] = p
                self.solid_q[f, k, 3:] = Rotation.from_matrix(Rm).as_quat()
            for k, part in enumerate(self.parts):
                p, q = kin.visual_pose(part)
                self.visual[f, k, :3, :3] = Rotation.from_quat(q).as_matrix()
                self.visual[f, k, :3, 3] = p
                self.visual[f, k, 3, 3] = 1.0
        self.tcp_error = float(self.errors.max())
        shot = self.joints[self.preroll:]
        self.joint_speed = np.abs(np.diff(shot, axis=0)).max(axis=0) * self.fps
        limit = np.tile(FR3_SPEED_LIMITS, 2)
        self.over_limit = [f"{'left' if k < 7 else 'right'} j{k % 7 + 1} {self.joint_speed[k]:.2f}"
                           for k in np.flatnonzero(self.joint_speed > limit)]

    def pose_right(self, frame: int, tcp, hand_q) -> None:
        """Re-pose the right arm at shot frame ``frame`` (IK from the frame before) and hold that pose to the end; the
        left arm keeps its planned joints."""
        cell, kin = self.cell, self.cell.kin
        row = self.preroll + int(frame)
        if row >= len(self.t):
            return
        ql, prev = self.joints[row, :7].copy(), self.joints[row - 1, 7:].copy()
        try:
            qr = kin.solve_right_tcp(tcp, prev)
        except RuntimeError:
            self.unreached.append((round(float(self.t[row]), 2), "right"))
            qr = prev
        # never an IK branch jump: the arm moves towards the solution at most at 85 % of the FR3 joint speed limits
        step = 0.85 * np.asarray(FR3_SPEED_LIMITS, float) / self.fps
        qr = prev + np.clip(qr - prev, -step, step)
        lq = self.tracks["left_hand"](float(self.t[row]))
        kin.set_dual_arm_q(ql, qr)
        kin.set_dual_hand_q(lq, hand_q)
        self.errors[row, 1] = float(np.linalg.norm(kin.right_tcp_pose()[:3] - tcp[:3]))
        solid = np.zeros((len(self.solids), 7), np.float32)
        for k, s in enumerate(self.solids):
            Rm, p = kin.solid_pose(s)
            solid[k, :3] = p
            solid[k, 3:] = Rotation.from_matrix(Rm).as_quat()
        visual = np.zeros((len(self.parts), 4, 4), np.float32)
        for k, part in enumerate(self.parts):
            p, q = kin.visual_pose(part)
            visual[k, :3, :3] = Rotation.from_quat(q).as_matrix()
            visual[k, :3, 3] = p
            visual[k, 3, 3] = 1.0
        self.solid_q[row:] = solid
        self.visual[row:] = visual
        self.joints[row:, 7:] = qr
        self.tcp[row:, 1] = tcp
        self.closed[row:, 1] = hand_closed(hand_q, cell.q["right"]["grip"])
        shot = self.joints[self.preroll:]
        self.joint_speed = np.abs(np.diff(shot, axis=0)).max(axis=0) * self.fps
        self.over_limit = [f"{'left' if k < 7 else 'right'} j{k % 7 + 1} {self.joint_speed[k]:.2f}"
                           for k in np.flatnonzero(self.joint_speed > np.tile(FR3_SPEED_LIMITS, 2))]

    def replan(self, t0: float, frames: dict) -> int:
        """Re-plan from shot time t0 with the given phase frames (measured on the film): the new tracks are blended
        into the running ones over ``blend_s`` and the arms re-solved from the frame at t0. Returns that frame."""
        self.frames = dict(self.frames, **frames)
        new = storyboard(self.cell, self.cfg, self.frames)
        for key in ("left", "right"):
            self.tracks[key] = Blend(self.tracks[key], new[key], t0, self.blend_s)
        first = self.preroll + int(np.ceil(t0 * self.fps - 1e-9))
        self._pose(first)
        self.replans.append((round(t0, 3), sorted(frames)))
        return first

    # ------------------------------------------------------------ grips and frames
    def _grips(self) -> list[Grip]:
        names = [s.name for s in self.solids]

        def pad(side, finger):
            return next(k for k, name in enumerate(names) if name.startswith(f"{side}_hand/{side}_{finger}_elastomer"))

        out = []
        for h, side in enumerate(("left", "right")):
            closed = self.closed[:, h] >= CLOSED
            edges = np.flatnonzero(np.diff(np.r_[0, closed.astype(int), 0]))
            for i, (a, b) in enumerate(zip(edges[::2], edges[1::2])):
                t_off = self.t[b] if b < len(self.t) else np.inf
                kind = ("hold" if side == "left" else "pinch") if i == 0 else "edge"
                fingers = ("thumb", "index", "middle") if kind == "hold" else ("thumb", "index")
                out.append(Grip(side, float(self.t[a]), float(t_off), tuple(pad(side, f) for f in fingers), kind))
        return sorted(out, key=lambda g: g.t_on)

    def pad_centres(self, frame: int, grips=None) -> np.ndarray:
        """Nominal bag-frame centres of the given grips' pads at a choreography frame (row index)."""
        out = []
        for gr in grips if grips is not None else self.grips:
            for k in gr.pads:
                c = np.asarray(self.solids[k].vertices, float).mean(axis=0)
                q = self.solid_q[frame, k].astype(float)
                out.append(Rotation.from_quat(q[3:]).apply(c) + q[:3])
        return self.to_bag(np.array(out))

    @staticmethod
    def measured_frame(film: np.ndarray, rest: np.ndarray, select: np.ndarray):
        """The rigid frame (R, o) that best maps the bag-frame rest positions of the selected particles onto the film
        (Kabsch): the bag's own frame as it hangs."""
        A, B = rest[select], film[select]
        ca, cb = A.mean(axis=0), B.mean(axis=0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Rotation.from_matrix(Vt.T @ D @ U.T)
        return R, cb - R.apply(ca)

    def edge_frame(self, film: np.ndarray, uv: np.ndarray, piece: np.ndarray, tris: np.ndarray, which: str,
                   below: float):
        """The frame of the film where a grab closes, placed so that the grab's nominal point lands on it: for "far"
        and "near" that panel's torn top edge, ``below`` under it; for "tab" the strip's pre-torn end. u along the
        film's rows, n away from the robot (out of the far panel, into the near one)."""
        grips = self.cfg["grips"]
        W = float(uv[:, 0].max())
        panel = {"far": 0, "near": 1, "tab": 2}[which]
        sel = np.flatnonzero(piece == panel)
        at = np.asarray(grips[which]["at"], float)
        goal = [at[0] + 0.5 * W, at[1] if which == "tab" else float(uv[sel, 1].max()) - below]
        k = sel[cKDTree(uv[sel]).query(goal)[1]]
        row = sel[np.abs(uv[sel, 1] - uv[k, 1]) < 1e-7]
        row = row[np.argsort(uv[row, 0])]
        j = int(np.searchsorted(uv[row, 0], uv[k, 0]))
        a, b = row[max(j - 3, 0)], row[min(j + 3, len(row) - 1)]
        u_axis = film[b] - film[a]
        u_axis /= np.linalg.norm(u_axis)
        t = tris[(tris == k).any(axis=1)]
        nrm = np.cross(film[t[:, 1]] - film[t[:, 0]], film[t[:, 2]] - film[t[:, 0]]).sum(axis=0)
        away = self.R.apply([0.0, 0.0, 1.0])  # away from the robot
        nrm = nrm - np.dot(nrm, u_axis) * u_axis
        nrm *= np.sign(np.dot(nrm, away)) / np.linalg.norm(nrm)
        R = Rotation.from_matrix(np.column_stack([u_axis, np.cross(nrm, u_axis), nrm]))
        return R, film[k] - R.apply(np.r_[at, 0.0])

    def measure(self, phase: str, film, rest, uv, piece, tris, below: float) -> dict:
        """The frames a phase is aimed with, measured on the simulated film. "press": the top panel's surface at the
        press point. "tab": the bag's line frame (the rigid fit of the body's top band, ``measured_frame``) and the
        tab's frame: its patch's centre, its own normal (out of the bag), and in its plane the direction towards its
        measured free end, round which the hand reaches."""
        W = float(uv[:, 0].max())
        if phase == "press":
            at = np.asarray(self.cfg["grips"]["press"]["at"], float)
            near = (piece == 0) & (np.linalg.norm(uv - [at[0] + 0.5 * W, at[1]], axis=1) < 0.015)
            return {"press": (self.R, film[near].mean(axis=0) - self.R.apply(np.r_[at, 0.0]))}
        top = (piece != 2) & (uv[:, 1] > float(uv[piece != 2, 1].max()) - 0.06)
        R, o = self.measured_frame(film, rest, top)
        # the tab's plane: the least-spread direction of the whole tab's particles (robust to its wrinkles)
        flap = (piece == 2) & (uv[:, 0] <= float(self.cfg["bag"]["pretorn_m"]) + 1e-9)
        X = film[flap] - film[flap].mean(axis=0)
        n_tab = np.linalg.eigh(X.T @ X)[1][:, 0]
        # out of the bag, whether the tab lies flat (up) or hangs over the side (outward, -u): never flipping
        if np.dot(n_tab, self.R.apply([-1.0, 0.0, 1.0])) < 0.0:
            n_tab = -n_tab
        at = np.asarray(self.cfg["grips"]["tab"]["at"], float)
        near = (piece == 2) & (np.linalg.norm(uv - [at[0] + 0.5 * W, at[1]], axis=1) < 0.006)
        end = (piece == 2) & (uv[:, 0] < 0.002) & (np.abs(uv[:, 1] - at[1]) < 0.006)  # the tab's free end
        ref = film[end].mean(axis=0) - film[near].mean(axis=0)  # the hand reaches round it, however the tab hangs
        ref = ref - np.dot(ref, n_tab) * n_tab
        ref /= np.linalg.norm(ref)
        R_tab = Rotation.from_matrix(np.column_stack([np.cross(ref, n_tab), ref, n_tab]))
        return {"line": (R, o), "tab": (R_tab, film[near].mean(axis=0) - R_tab.apply(np.r_[at, 0.0]))}

    def __getstate__(self):  # the frames, without the MuJoCo workcell and the tracks
        return {k: v for k, v in self.__dict__.items() if k not in ("cell", "tracks")}

    def to_bag(self, points: np.ndarray) -> np.ndarray:
        """World points in the nominal bag frame (u, v, n)."""
        return self.R.inv().apply(np.asarray(points, float) - self.o)

    def to_world(self, points: np.ndarray) -> np.ndarray:
        return self.R.apply(np.asarray(points, float)) + self.o


__all__ = ["CLOSED", "Choreography", "Grip", "storyboard"]
