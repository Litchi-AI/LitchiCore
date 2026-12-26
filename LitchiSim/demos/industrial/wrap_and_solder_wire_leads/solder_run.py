"""The solder shot as a frame-stepped run. The leads start as the wrap left them (the tool change happens at a
camera cut): the right hand holds the iron, the left a stick of solder wire.

Planning: the joints' heat, the stick's melting and the molten solder (solder.JointSolder) are run once along the
planned tool poses, the left hand feeding exactly what melts there; the arm references follow that plan (continuous
IK from an anchor per joint). The shot itself is coupled: each frame the robot tracks the plan for 1/fps s, then
the solder physics advances with the iron and the stick where the robot actually put them. The stick's free end is
shortened by what actually melted, and the left hand's track is shifted along the stick by the melt short of (or
beyond) the plan's, so the wire end stays at the joint.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.interpolate import CubicSpline

from .cell import Cell
from .motion import SolderPlan, anchored_trajectory
from .solder import JointSolder


def joint_geometry(cell, k):
    """Post (at the hook's height), the lead's centreline and its stripped segments."""
    w = cell.fixture.wires[k]
    line = w.centerline(cell.body_q)
    bare = np.array([kind == "bare" for kind in w.kinds])
    post = cell.fixture.posts[k].copy()
    near = np.linalg.norm(line[:-1, :2] - post[:2], axis=1) < 0.003
    post[2] = float(line[:-1][near & bare, 2].mean()) if (near & bare).any() else post[2]
    return post, line, bare


def shot_duration(cfg: dict, n_joints: int) -> float:
    """Length of the solder shot: the plan (SolderPlan from t_start = 1 s) and 1.5 s for the last joint to freeze."""
    tm = {k: float(v) for k, v in cfg["stage_solder"]["timing"].items()}
    return 1.0 + (n_joints - 1) * tm["pitch"] + tm["iron_out"] + tm["withdraw"] + 1.5


class Joints:
    """The joints' solder physics over a shot: each joint starts at its window and ends once it has frozen."""

    def __init__(self, cfg: dict, plan: SolderPlan, geos: dict):
        self.cfg, self.plan, self.geos = cfg, plan, geos
        self.free0 = float(cfg["solder_wire"]["free_length"])
        self.reach = float(cfg["solder"]["box"][0]) + 0.005
        self.active, self.done = {}, {}
        self.consumed_before = 0.0
        self.log = {}

    @property
    def consumed(self) -> float:
        return self.consumed_before + sum(js.consumed for js in self.active.values())

    @property
    def free(self) -> float:
        """Free length of the stick beyond the pinch."""
        return self.free0 - self.consumed

    def frame(self, t0: float, t1: float, iron_pose: np.ndarray, stick):
        """Advance every joint from t0 to t1 with the iron at ``iron_pose`` (4 x 4) and the stick at
        ``stick(consumed) -> (pinch, z)``. Returns {joint: surface} for joints holding molten or frozen solder."""
        plan = self.plan
        for n, k in enumerate(plan.order):
            if k not in self.active and k not in self.done and t0 >= plan.windows[n][0]:
                post, line, bare = self.geos[k]
                # all wire melted so far, a joint still freezing included (the stick end is where it has melted to)
                self.active[k] = JointSolder(self.cfg, post, line, bare, self.free)
                self.log[k] = []
        surfaces = {}
        for k, js in list(self.active.items()):
            near_i = np.all(np.abs(iron_pose[:3, 3] - js.post) < self.reach)
            pinch, z = stick(self.consumed)
            end = pinch + self.free * z
            near_s = np.all(np.abs(end - js.post) < self.reach)
            st = js.frame(t0, t1, iron_pose if near_i else None, (pinch, z) if near_s else None)
            st["t"] = round(t1, 4)
            self.log[k].append(st)
            if st["pool_mm3"] > 0:
                surfaces[k] = js.surface()
            n = plan.order.index(k)
            w1 = plan.windows[n][1]
            if t1 > w1 and ((st["frozen"] and st["melted_mm3"] > 0) or t1 > w1 + 3.0):
                self.done[k] = js
                self.consumed_before += js.consumed
                del self.active[k]
        return surfaces


class SolderRun:
    SETTLE = 0.5    # s the hands settle on the tools after the cut (not measured)

    def __init__(self, cfg: dict, wire_state, *, fps: float = 30.0, rate: float = 200.0, log=print):
        self.cfg, self.log = cfg, log
        self.cell = cell = Cell(cfg, "solder")
        if wire_state is not None:
            cell.load_wire_state(wire_state)
        self.geos = {k: joint_geometry(cell, k) for k in range(len(cell.fixture.wires))}
        posts = [self.geos[k][0] for k in range(len(self.geos))]
        self.plan = plan = SolderPlan(cell, cfg, posts, 1.0,
                                      hooks={k: (g[1], g[2]) for k, g in self.geos.items()})
        self.t_end = shot_duration(cfg, len(plan.order))
        assert abs(self.t_end - (plan.t_end + 1.5)) < 1e-9
        self.fps, self.free0 = fps, float(cfg["solder_wire"]["free_length"])

        # planning pass: the solder physics along the planned poses gives the feed (consumed length over time)
        clock = time.time()
        times = np.arange(0.0, self.t_end + 1e-9, 1.0 / fps)
        joints, consumed = Joints(cfg, plan, self.geos), [0.0]
        for t0, t1 in zip(times[:-1], times[1:]):
            def planned_stick(c, t=t0):
                pinch, rs = plan.stick(t, c)
                return pinch, rs.apply([0.0, 0.0, 1.0])
            joints.frame(t0, t1, plan.iron_pose(t0), planned_stick)
            consumed.append(joints.consumed)
        self.plan_times, self.plan_consumed = times, np.array(consumed)
        log(f"solder plan {time.time() - clock:.0f} s: {1000 * consumed[-1]:.2f} mm of wire melted")

        q0 = cell.ready_q(cell.grip["left"].closure)
        anchors = [w[0] + float(cfg["stage_solder"]["timing"]["approach"]) for w in plan.windows]
        clock = time.time()
        rt, refs, worst = anchored_trajectory(cell, lambda t: plan.targets(t, self.planned_consumed(t)), q0, anchors,
                                              0.0, self.t_end, rate)
        self.ik_worst = {k: (1000 * v[0], v[1]) for k, v in worst.items()}
        log(f"IK {time.time() - clock:.1f} s; worst pose error mm (at s) {self.ik_worst}")
        self.spline = CubicSpline(rt, refs, bc_type="clamped")
        self.d1, self.d2 = self.spline.derivative(1), self.spline.derivative(2)
        q0 = refs[0].copy()
        cell.set_q(q0)
        cell.stick_free_length(self.free0)
        cell.forward()
        dt = self.dt = cell.dt
        for k in range(int(round(self.SETTLE / dt))):     # the leads settle with the tools at the first poses
            cell.step(k * dt)
        self.joints = Joints(cfg, plan, self.geos)
        self.feed = np.zeros(len(cell.arm["left"]))
        self.every = int(round(1.0 / fps / dt))
        self.k, self.k_end = 0, int(round(self.t_end / dt))
        self.surfaces = {}           # joint -> latest (vertices, faces)
        self.tip_err = []
        self.posed_gap = (np.inf, "", "")
        cell.max_pen, cell.pen_at = 0.0, None        # measured over the shot, not the settling
        self.clock = time.time()

    def planned_consumed(self, t) -> float:
        return float(np.interp(t, self.plan_times, self.plan_consumed))

    def feed_correction(self, t) -> np.ndarray:
        """Left-arm joint offset that moves the stick's pinch along the stick by the melt short of (or beyond) the
        plan's: the hand feeds what actually melts, as a person feeds solder wire by eye and feel."""
        shift = self.joints.consumed - self.planned_consumed(t)
        z = self.plan.stick(t, 0.0)[1].apply([0.0, 0.0, 1.0])
        jac = self.cell.point_jacobian("left", self.cell.stick_pose()[0])
        return jac.T @ np.linalg.solve(jac @ jac.T + 1e-8 * np.eye(6), np.r_[shift * z, 0.0, 0.0, 0.0])

    @property
    def t(self) -> float:
        return self.k * self.dt

    @property
    def done(self) -> bool:
        return self.k >= self.k_end

    def step_frame(self):
        """Advance the robot one video frame, then the solder physics with the tools where they are."""
        cell = self.cell
        t0 = self.t
        arm_ids = np.r_[cell.arm["left"], cell.arm["right"]]
        cell.stick_free_length(self.joints.free)
        left = cell.arm["left"]
        feed = self.feed_correction(t0)       # reached at the end of the frame (the arms are posed: no jumps)
        feed0, feed_rate, self.feed = self.feed, (feed - self.feed) * self.fps, feed
        for _ in range(self.every):
            if self.done:
                break
            t = self.t
            t1 = t + self.dt                    # the step's references are those at its end
            cell.target[arm_ids] = self.spline(t1)[arm_ids]
            cell.target[left] += feed0 + feed_rate * (t1 - t0)
            cell.target_velocity[arm_ids] = self.d1(t1)[arm_ids]
            cell.target_velocity[left] += feed_rate
            cell.target_acceleration[arm_ids] = self.d2(t1)[arm_ids]
            cell.step(t)
            self.k += 1
        self.posed_gap = min(self.posed_gap, cell.check_posed(self.t), key=lambda g: g[0])
        ip, ir = cell.tool_tip()
        self.tip_err.append(float(np.linalg.norm(ip - self.plan.iron(self.t)[0])))
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = ir.as_matrix(), ip
        sp, sr = cell.stick_pose()
        self.surfaces.update(self.joints.frame(t0, self.t, pose, lambda c: (sp, sr.apply([0.0, 0.0, 1.0]))))

    def report(self) -> dict:
        cell = self.cell
        last = {k: v[-1] for k, v in self.joints.log.items() if v}
        return {"windows": self.plan.windows, "ik_worst_mm": self.ik_worst, "wall_s": time.time() - self.clock,
                "max_penetration_mm": 1000 * cell.max_pen, "max_penetration_at": cell.pen_at,
                "posed_penetration_mm": 1000 * cell.posed_pen, "posed_penetration_at": cell.posed_pen_at,
                "posed_min_gap_mm": 1000 * self.posed_gap[0], "posed_min_gap_at": list(self.posed_gap[1:]),
                "ms_per_step": {k: 1e3 * v / max(self.k, 1) for k, v in cell.dyn.timing.items()},
                "velocity_force_bound_N": cell.dyn.velocity_force_bound,
                "iron_tracking_mm": {"mean": 1000 * float(np.mean(self.tip_err or [0])),
                                     "max": 1000 * float(np.max(self.tip_err or [0]))},
                "peak_arm_speed_ratio": cell.peak_arm_speed_ratio, "min_joint_margin": float(cell.joint_margin().min()),
                "consumed_mm": {"planned": 1000 * float(self.plan_consumed[-1]), "actual": 1000 * self.joints.consumed},
                "joints": {cell.fixture.wires[k].name: s for k, s in last.items()},
                "peak_joint_C": {cell.fixture.wires[k].name: max(r["T"] for r in v)
                                 for k, v in self.joints.log.items()}}
