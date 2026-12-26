"""The wrap shot as a frame-stepped run: the leads settle, both arms move from the ready pose to the first lead, then
per lead the left hand pinches the jacket and the tweezers wrap and crimp the stripped end (motion.WrapPlan).

Arm references are solved offline by continuous IK from anchors inside each wrap (the right arm over the whole plan,
the left arm per lead); the arms' impedance servos track them while the left thumb and index servo to the pinch
closure and the fingers squeeze the tweezers. The wrap is closed loop: once the left pinch has settled the bare end
is measured, the tweezers come down to its height and the right arm is re-solved.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.interpolate import CubicSpline

from .cell import Cell
from .choreography import ease
from .motion import WrapPlan, anchored_trajectory


class WrapRun:
    SETTLE = 0.5    # s the leads settle under gravity while the robot holds its ready pose

    def __init__(self, cfg: dict, order, *, fps: float = 30.0, rate: float = 200.0, log=print):
        self.cfg, self.log = cfg, log
        self.cell = cell = Cell(cfg)
        st = cfg["stage"]
        self.order = list(order)
        dt = self.dt = cell.dt
        self.home = home = cell.ready_q(float(st["left_open_closure"]))
        cell.set_q(home)
        cell.forward()
        self.k = 0
        while self.k * dt < self.SETTLE - 0.5 * dt:
            cell.step(self.k * dt)
            self.k += 1
        self.seen = cell.fixture.seen_posts(cell.body_q)
        lines = [w.centerline(cell.body_q) for w in cell.fixture.wires]
        t_reach = float(st["reach_s"])
        self.t0 = t0 = self.SETTLE + t_reach
        self.plan = plan = WrapPlan(cell, cfg, self.seen, lines, self.order, t0 + 0.8)

        clock = time.time()
        times, refs, worst = anchored_trajectory(cell, plan.targets, home, self._anchors(plan.windows[0]), t0,
                                                 plan.t_end, rate, sides=("right",))
        left_t, left_q = [], []
        worst["left"] = (0.0, None)     # the right arm's pass solves the left arm too; that track is not used
        for window, (a, b) in zip(plan.windows, plan.left_segments):
            seg_t, seg_q, seg_worst = anchored_trajectory(cell, plan.targets, home, self._anchors(window), a, b,
                                                          rate, sides=("left",))
            left_t.append(seg_t)
            left_q.append(seg_q[:, cell.arm["left"]])
            worst["left"] = max(worst["left"], seg_worst["left"], key=lambda v: v[0])
        self.left_t, left_q = np.concatenate(left_t), np.vstack(left_q)
        self.ik_worst = {k: (1000 * v[0], v[1]) for k, v in worst.items()}
        log(f"IK {time.time() - clock:.1f} s; worst pose error mm (at s) {self.ik_worst}")
        q_first = refs[0].copy()
        q_first[cell.arm["left"]] = left_q[0]
        # C2 splines through the joint-space reach and the IK references: position, velocity, acceleration
        self.reach_t = np.arange(self.SETTLE, t0, 1.0 / rate)
        self.reach_q = home + np.array([float(ease((x - self.SETTLE) / t_reach)) for x in self.reach_t])[:, None] \
            * (q_first - home)
        self.times, self.refs = times, refs
        self._spline()
        self.left_spline = CubicSpline(np.r_[self.reach_t, self.left_t],
                                       np.vstack([self.reach_q[:, cell.arm["left"]], left_q]), bc_type="clamped")

        self.every = int(round(1.0 / fps / dt))
        self.k_end = int(round((plan.t_end + 0.5) / dt))
        self.gaps = np.array(st["right_closure_gaps"])   # [[outer leg separation at the grip, closure], ...]
        self.aimed, self.aim_mm = set(), {}
        self.tip_err, self.tip_err_max = [], (0.0, None)
        self.posed_gap = (np.inf, "", "")
        self.clock = time.time()

    # ------------------------------------------------------------------ references
    def _anchors(self, window):
        t_push = window[0] + self.plan.push_start
        return [t_push + 0.9, t_push + 1.85, t_push + 2.5, t_push + 3.4]

    def _spline(self):
        self.spline = CubicSpline(np.r_[self.reach_t, self.times], np.vstack([self.reach_q, self.refs]),
                                  bc_type="clamped")

    def reference(self, t):
        if t < self.SETTLE:
            z = np.zeros_like(self.home)
            return self.home, z, z
        tc = min(t, self.times[-1])
        q, qd, qdd = self.spline(tc), self.spline(tc, 1), self.spline(tc, 2)
        tl, ids = min(t, self.left_t[-1]), self.cell.arm["left"]
        q[ids], qd[ids], qdd[ids] = self.left_spline(tl), self.left_spline(tl, 1), self.left_spline(tl, 2)
        return q, qd, qdd

    def _aim(self, n: int, t: float):
        """Closed loop: measure the pinched lead, aim the tweezers at it, re-solve the right arm from here."""
        cell, plan = self.cell, self.plan
        off = plan.aim(n, cell, self.seen[self.order[n]])
        self.aim_mm[cell.fixture.wires[self.order[n]].name] = np.round(1000 * off, 3).tolist()
        cols = cell.arm["right"]
        i0 = int(np.searchsorted(self.times, t))
        qr = self.refs[max(i0 - 1, 0)].copy()
        for i in range(i0, len(self.times)):
            p_r, r_r = plan.targets(self.times[i])[1]
            qr[cols] = cell.solve("right", p_r, r_r, qr, iters=60)[0]
            self.refs[i, cols] = qr[cols]
        self._spline()
        self.log(f"aim lead {n} at {t:.2f} s: offset mm {np.round(1000 * off, 3).tolist()}, bare end "
                 f"{1000 * plan.lateral:.2f} mm sideways of its design line")

    # ------------------------------------------------------------------ stepping
    @property
    def t(self) -> float:
        return self.k * self.dt

    @property
    def done(self) -> bool:
        return self.k >= self.k_end

    def active(self) -> int:
        """Index (into order) of the lead being worked on."""
        return next((i for i, (_, b) in enumerate(self.plan.windows) if self.t < b), len(self.plan.windows) - 1)

    def substep(self):
        cell, plan = self.cell, self.plan
        t = self.t
        for n, (t_aim, _) in enumerate(plan.aims):
            if n not in self.aimed and t >= t_aim - 0.05:
                self.aimed.add(n)
                self._aim(n, t)
        arm_ids = np.r_[cell.arm["left"], cell.arm["right"]]
        t1 = t + self.dt                                    # the step's references are those at its end
        q, qd, qdd = self.reference(t1)
        cell.target[arm_ids] = q[arm_ids]
        cell.target_velocity[arm_ids] = qd[arm_ids]
        cell.target_acceleration[arm_ids] = qdd[arm_ids]
        cell.target_velocity[cell.hand["left"]] = cell.target_velocity[cell.hand["right"]] = 0.0
        cell.target[cell.hand["left"]] = cell.pinch_q(plan.left_closure(t1))
        tw = cell.tweezers
        legs = cell.legs()          # the right fingers follow the legs they squeeze (the pen grip)
        sep = float(tw.lever * (np.tan(legs[0]) + np.tan(legs[1])) + 4 * tw.segments[-1][2])
        cell.target[cell.hand["right"]] = cell.pinch_q(float(np.interp(sep, self.gaps[:, 0], self.gaps[:, 1])))
        cell.squeeze(plan.squeeze(t))
        if t >= self.t0:
            err = float(np.linalg.norm(cell.tool_tip()[0] - plan.tip(t)))
            self.tip_err.append(err)
            if err > self.tip_err_max[0]:
                self.tip_err_max = (err, round(t, 3))
        cell.step(t)
        self.k += 1

    def step_frame(self):
        """Advance one video frame."""
        for _ in range(self.every):
            if self.done:
                break
            self.substep()
        self.posed_gap = min(self.posed_gap, self.cell.check_posed(self.t), key=lambda g: g[0])

    # ------------------------------------------------------------------ results
    def report(self) -> dict:
        cell = self.cell
        r = {"windows": self.plan.windows, "order": self.order, "aim_mm": self.aim_mm, "ik_worst_mm": self.ik_worst,
             "wall_s": time.time() - self.clock, "max_penetration_mm": 1000 * cell.max_pen,
             "max_penetration_at": cell.pen_at, "posed_penetration_mm": 1000 * cell.posed_pen,
             "posed_penetration_at": cell.posed_pen_at, "posed_min_gap_mm": 1000 * self.posed_gap[0],
             "posed_min_gap_at": list(self.posed_gap[1:]),
             "ms_per_step": {k: 1e3 * v / max(self.k, 1) for k, v in cell.dyn.timing.items()},
             "velocity_force_bound_N": cell.dyn.velocity_force_bound,
             "tip_tracking_mm": {"mean": 1000 * float(np.mean(self.tip_err or [0])),
                                 "max": 1000 * self.tip_err_max[0], "max_at": self.tip_err_max[1]},
             "peak_arm_speed_ratio": cell.peak_arm_speed_ratio, "min_joint_margin": float(cell.joint_margin().min())}
        for k in self.order:
            w, post = cell.fixture.wires[k], cell.fixture.posts[k]
            tip = w.centerline(cell.body_q)[-1]
            r[w.name] = {"wrap_deg": w.turn_deg(cell.body_q),
                         "tip_from_post_axis_mm": 1000 * float(np.hypot(*(tip - post)[:2])),
                         "tip_height_mm": 1000 * float(tip[2] - post[2])}
        r["plastic_work_mJ"] = {w.name: 1000 * float(e) for w, e in zip(cell.fixture.wires, cell.wires.plastic_work)}
        return r
