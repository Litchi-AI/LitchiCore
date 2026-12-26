"""The right arm's motion on the shared dual-FR3 + Sharpa Wave workcell: slide the sheet to the desk's edge with the
index and middle fingertips, look at where it went, pinch the overhang (thumb above, index below) and lift it.

The workcell, its IK and the hand collision meshes are the courier bag's (``courier_bag.tools.previz.Workcell``,
``previz_robot.DualWaveKinematics``); the pinch frame is ``courier_bag.choreography.pinch_geometry`` /
``pinch_rotation``. The TCP follows minimum-jerk segments between keys (``previz.Track``), the hand postures blend the
same way (``previz.HandTrack``). Every frame is solved by IK from the previous one, inside joint ranges narrowed by
``robot.limit_margin`` on each side. The left arm rests at its default pose.

Keys (``shot.timing``, seconds): approach, touch, press, slide, lift, look (the robot measures the sheet's edge on the
simulated sheet), out, under, in, close, lifted, end. Points are in the workcell frame (desk top z = 0).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from demos.household.courier_bag.choreography import pinch_geometry, pinch_rotation
from demos.household.courier_bag.tools.previz import FR3_SPEED_LIMITS, HandTrack, Track, Workcell, hand_rotation

ROOT = Path(__file__).resolve().parents[3]
SLIDE_PADS = ("_index_", "_middle_")      # the two fingers whose tips (pad and tip shell) rake the sheet


def workcell(robot: dict) -> Workcell:
    """The courier bag's workcell from the config's ``robot`` section (paths relative to the LitchiSim directory)."""
    robot = {k: v for k, v in robot.items() if k not in ("limit_margin", "postures")}
    for key in ("carrier_mjcf", "sharpa_mjcf", "fr3_visual_mesh_dir"):
        path = Path(robot[key]).expanduser()
        robot[key] = str(path if path.is_absolute() else ROOT / path)
    return Workcell(robot)


def _posture(kin, base: np.ndarray, joints: dict) -> np.ndarray:
    q = base.copy()
    for name, value in joints.items():
        q[kin._hand_qadr[name]] = float(value)
    return q


class Motion:
    """Per-frame workcell poses (arm joints, hand joints, hand collision solids, visual parts) for the shot."""

    def __init__(self, cfg: dict):
        margin = float(cfg["robot"]["limit_margin"])
        postures = cfg["robot"]["postures"]
        self.cell = cell = workcell(cfg["robot"])
        kin = cell.kin
        # joint ranges narrowed by the margin on each side: the IK never goes closer to a limit
        span = kin._right_hi - kin._right_lo
        self.range = (kin._right_lo.copy(), kin._right_hi.copy())
        kin._right_lo = kin._right_lo + margin * span
        kin._right_hi = kin._right_hi - margin * span
        open_q = kin.profile_q("OPEN")
        grip_q = kin.profile_q("SLICE_GRASP")
        q = {name: _posture(kin, grip_q if p.get("base") == "grip" else open_q, p["joints"]) for name, p in postures.items()}
        self.q = {name: kin.mirror_q(v) for name, v in q.items()}          # right-hand qpos
        self.q_left = cell.q["left"]["open"]
        kin.set_dual_arm_q(kin.default_left_q, kin.default_right_q)
        self.solids_all = [s for s in kin.solids() if s.kind == "hand"]
        self.solids = [s for s in self.solids_all if s.side == "right"]
        self.parts = kin.all_visual_parts
        # contact groups for the report: 0 thumb pad, 1 index pad, 2 middle pad, 3 the rest of the hand
        self.groups = [0 if "thumb_elastomer" in s.name else 1 if "index_elastomer" in s.name
                       else 2 if "middle_elastomer" in s.name else 3 for s in self.solids]
        self.pinch = pinch_geometry(kin, self.solids_all, "right", self.q["pinch"], self.q_left)
        self.pinch_open = pinch_geometry(kin, self.solids_all, "right", self.q["open"], self.q_left)
        shot = cfg["shot"]
        self.shot = shot
        self.fps = float(cfg["solver"]["fps"])
        self.n = int(round(float(shot["timing"]["end"]) * self.fps)) + 1
        self.t = np.arange(self.n) / self.fps
        self.joints = np.zeros((self.n, 7))
        self.hand = np.zeros((self.n, len(self.q["open"])))
        self.errors = np.zeros(self.n)
        self.solid_q = np.zeros((self.n, len(self.solids), 7), np.float32)
        self.local_solids = np.empty(self.solid_q.shape, dtype=np.float64)
        self.visual = np.zeros((self.n, len(self.parts), 4, 4), np.float32)
        self.unreached = []
        # the slide: the hand's orientation and where its two fingertip pads sit in the TCP frame
        sl = shot["slide"]
        self.R_slide = hand_rotation(sl["fingers"], sl["palm"])
        self.slide_low, self.slide_mid = self._pads_below(self.R_slide, self.q["slide"], SLIDE_PADS)
        pc = shot["pinch"]
        self.R_pinch = pinch_rotation(self.pinch, pc["normal"], pc["edge"])
        self.look = None
        self.tracks = self._tracks(dict(edge_y=float(pc["nominal_edge_y"]), z=0.0))
        self._solve(0)

    # ------------------------------------------------------------ geometry
    def _local(self, q_hand):
        """Right-hand solids' vertices in the TCP frame at a hand posture."""
        kin = self.cell.kin
        kin.set_dual_hand_q(self.q_left, q_hand)
        tcp = kin.right_tcp_pose()
        to_tcp = Rotation.from_quat(tcp[3:]).inv()
        out = {}
        for s in self.solids:
            Rm, p = kin.solid_pose(s)
            out[s.name] = to_tcp.apply(np.asarray(s.vertices, float) @ Rm.T + p - tcp[:3])
        return out

    def _pads_below(self, R, q_hand, pads):
        """The lowest point (world z, relative to the TCP) of the given pads at rotation R, and the midpoint of each
        pad's lowest vertex (relative to the TCP, world axes)."""
        local = self._local(q_hand)
        lows = []
        for name, v in local.items():
            if any(p in name for p in pads):
                w = R.apply(v)
                lows.append(w[np.argmin(w[:, 2])])
        lows = np.array(lows)
        return float(lows[:, 2].min()), lows.mean(axis=0)

    def slide_tcp(self, point, depth):
        """TCP pose with the fingertip pads' midpoint over ``point`` (x, y) and their lowest point at z = depth."""
        p = np.array([point[0] - self.slide_mid[0], point[1] - self.slide_mid[1], depth - self.slide_low])
        return np.r_[p, self.R_slide.as_quat()]

    def pinch_tcp(self, point, geometry=None):
        """TCP pose with the pinch point (between the pads) at ``point``."""
        g = self.pinch if geometry is None else geometry
        return np.r_[np.asarray(point, float) - self.R_pinch.apply(g["p0"]), self.R_pinch.as_quat()]

    # ------------------------------------------------------------ plan
    def _tracks(self, look: dict):
        """The TCP and hand tracks from the keys, with the pinch placed from the looked-at sheet edge."""
        sh, T = self.shot, self.shot["timing"]
        sl, pc = sh["slide"], sh["pinch"]
        press = np.asarray(sl["press_at"], float)
        d = np.asarray(sl["direction"], float)
        d /= np.linalg.norm(d)
        slid = press + d * float(sl["distance_m"])               # the desk's edge lies along the slide direction
        z_touch = float(sl["touch_z"])
        z_press = float(sl["press_z"])
        tr = Track()
        tr.add(0.0, self.slide_tcp(press + np.asarray(sl["start_offset"], float)[:2],
                                   z_touch + float(sl["start_offset"][2])))
        tr.add(T["approach"], self.slide_tcp(press, z_touch + float(sl["hover_m"])))
        tr.add(T["touch"], self.slide_tcp(press, z_touch))
        tr.add(T["press"], self.slide_tcp(press, z_press))
        tr.add(T["slide"], self.slide_tcp(slid, z_press))
        tr.add(T["lift"], self.slide_tcp(slid, z_touch + float(sl["lift_m"])))
        # the pinch: ``inboard_m`` in from the measured edge, at the overhang's measured height
        x = float(pc["x"])
        edge_y, z = look["edge_y"], look["z"]
        target = np.array([x, edge_y - d[1] * float(pc["inboard_m"]), z])
        outside = target + np.r_[d, 0.0] * float(pc["out_m"])
        tr.add(T["out"], self.pinch_tcp(outside + [0.0, 0.0, float(pc["above_m"])], self.pinch_open))
        tr.add(T["under"], self.pinch_tcp(outside, self.pinch_open))
        tr.add(T["in"], self.pinch_tcp(target, self.pinch_open))
        tr.hold(T["close"])
        lift = target + np.asarray(pc["lift"], float)
        tr.add(T["lifted"], self.pinch_tcp(lift))
        for t_key, offset in pc["sway"]:
            tr.add(float(t_key), self.pinch_tcp(lift + np.asarray(offset, float)))
        tr.hold(T["end"])
        q = self.q
        hand = HandTrack([(0.0, q["slide"]), (T["lift"], q["slide"]), (T["out"], q["open"]), (T["in"], q["open"]),
                          (T["close"], q["pinch"])])
        return dict(right=tr, hand=hand)

    def _solve(self, first: int):
        cell, kin = self.cell, self.cell.kin
        cell.reseed_budget = 4
        cell.ql = kin.default_left_q.copy()
        if first > 0:
            cell.qr = self.joints[first - 1].copy()
        kin.set_dual_arm_q(kin.default_left_q, cell.qr)
        for f in range(first, self.n):
            t = self.t[f]
            rt, rq = self.tracks["right"](t), self.tracks["hand"](t)
            try:
                cell.qr = cell._solve("right", rt, cell.qr, t)
            except RuntimeError as error:
                self.unreached.append((round(float(t), 2), str(error)[:80]))
            kin.set_dual_arm_q(kin.default_left_q, cell.qr)
            kin.set_dual_hand_q(self.q_left, rq)
            self.errors[f] = float(np.linalg.norm(kin.right_tcp_pose()[:3] - rt[:3]))
            self.joints[f], self.hand[f] = cell.qr, rq
            data, link = kin.carrier_data, kin.right_link8_id
            flange = data.xmat[link].reshape(3, 3)
            for k, s in enumerate(self.solids):
                Rm, p = kin.solid_pose(s)
                self.solid_q[f, k, :3] = p
                self.solid_q[f, k, 3:] = Rotation.from_matrix(Rm).as_quat()
                # The hand posture at a time is independent of the paper.
                # Its world pose still depends on the solved arm.
                self.local_solids[f, k, :3] = flange.T @ (p - data.xpos[link])
                self.local_solids[f, k, 3:] = Rotation.from_matrix(flange.T @ Rm).as_quat()
            self._visual_parts(f)

    def _visual_parts(self, f):
        for k, part in enumerate(self.parts):
            p, qv = self.cell.kin.visual_pose(part)
            self.visual[f, k, :3, :3] = Rotation.from_quat(qv).as_matrix()
            self.visual[f, k, :3, 3] = p
            self.visual[f, k, 3, 3] = 1.0

    def update_visual(self, f):
        """Offline FK for the display meshes only, after CUDA has solved the arm."""
        kin = self.cell.kin
        kin.set_dual_arm_q(kin.default_left_q, self.joints[f])
        kin.set_dual_hand_q(self.q_left, self.hand[f])
        target = self.tracks["right"](self.t[f])
        self.errors[f] = float(np.linalg.norm(kin.right_tcp_pose()[:3] - target[:3]))
        self._visual_parts(f)

    def replan(self, frame: int, look: dict) -> None:
        """After the look: the pinch placed from the measured edge, re-solved from ``frame`` on."""
        self.look = dict(look, frame=frame)
        self.tracks = self._tracks(look)
        self._solve(frame)

    # ------------------------------------------------------------ checks
    def report(self) -> dict:
        lo, hi = self.range
        span = hi - lo
        margin = np.minimum(self.joints - lo, hi - self.joints) / span
        speed = np.abs(np.diff(self.joints, axis=0)).max(axis=0) * self.fps
        return dict(frames=self.n, tcp_error_mm=round(1e3 * float(self.errors.max()), 2),
                    joint_margin_min=round(float(margin.min()), 3),
                    joint_speed_frac=np.round(speed / FR3_SPEED_LIMITS, 3).tolist(),
                    unreached=self.unreached[:5], pinch_gap_mm=round(1e3 * self.pinch["gap"], 2),
                    pinch_reach_mm=round(1e3 * self.pinch["reach"], 1),
                    open_gap_mm=round(1e3 * self.pinch_open["gap"], 2))

    def clearance(self) -> dict:
        """Per phase the smallest distance (mm) from the desk box (top z = 0, 4 cm thick) to the right-hand solids that
        are not supposed to touch anything, and to every hand solid outside the contact phases."""
        T, desk = self.shot["timing"], self.shot["desk"]
        lo = np.array([desk["x0"], desk["y0"], -0.04])
        hi = np.array([desk["x1"], desk["y1"], 0.0])
        phases = dict(approach=(0.0, T["touch"], ()), slide=(T["touch"], T["lift"], SLIDE_PADS),
                      reach=(T["lift"], T["in"], ()), pinch=(T["in"], T["end"], ("thumb_elastomer", "index_elastomer")))
        out = {}
        for name, (a, b, touching) in phases.items():
            best = np.inf
            for f in range(int(a * self.fps), min(int(b * self.fps) + 1, self.n), 2):
                for k, s in enumerate(self.solids):
                    if any(p in s.name for p in touching):
                        continue
                    P = Rotation.from_quat(self.solid_q[f, k, 3:]).apply(s.vertices) + self.solid_q[f, k, :3]
                    d = np.maximum(np.maximum(lo - P, P - hi), 0.0)
                    outside = np.linalg.norm(d, axis=1)
                    inside = np.minimum((P - lo).min(axis=1), (hi - P).min(axis=1))
                    best = min(best, float(np.where(outside > 0.0, outside, -inside).min()))
            out[name] = round(1e3 * best, 1)
        return out
