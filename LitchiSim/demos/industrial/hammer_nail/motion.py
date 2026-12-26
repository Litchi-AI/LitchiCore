"""Joint-space torque control. IK sets targets only after the initial reset."""
from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf


def _blend(t, start, end, a, b):
    u = min(max((t - start) / (end - start), 0.), 1.)
    weight = u**3 * (10 - 15*u + 6*u*u)
    rate = 30*u*u*(1-u)**2 / (end - start)
    return a + (b-a)*weight, (b-a)*rate


class StrokeController:
    """Use the same free swing for each blow, updating aim from measured depth."""

    swing = np.array([0., 1., 0., -.30, 0., -.28, 0.])
    limits = np.array([87.]*4 + [12.]*3)

    def __init__(self, cfg, model, data, cap_height):
        self.task, self.robot = cfg["task"], cfg["robot"]
        self.model, self.data, self.scratch = model, data, mj.MjData(model)
        self.ee = model.body("panda_grasptarget").id
        self.kp, self.kd = (np.array(self.robot[k]) for k in ("kp", "kd"))
        self.centre = np.array([*self.task["nail_xy_m"], cap_height])
        self.local = np.array(self.task["hammer_face_local_m"])
        self.grip = self.task["hammer_grip_length_m"]
        self.start = self.task["strike_start_s"]
        self.fall = self.task["descent_s"]
        self.period = self.fall + self.task["recovery_s"]
        self.open = self.robot["open_half_width_m"]
        self.closed = self.robot["closed_half_width_m"] if self.task["grip_enabled"] else self.open
        self.turn = -1
        self.top = self._aim(0.) - self.task["windup_rad"]*self.swing
        x, y, z = self.task["hammer_grip_world_m"]
        high, low = self._ik(x, y, z+.12), self._ik(x, y, z)
        self.times = [0., .16, .74, 1.14, 1.79, self.start]
        self.goals = [high, high, low, low, high, self.top]
        self.contact_q = None
        data.qpos[:7], data.qpos[7:9] = high, self.open
        mjcf.kinematics(model, data)

    def _ik(self, x, y, z):
        def residual(q):
            d = self.scratch
            d.qpos[:7] = q
            mj.mj_kinematics(self.model, d)
            axis = np.diag([1., -1., -1.]) @ d.xmat[self.ee].reshape(3, 3).T
            return np.r_[d.xpos[self.ee] - [x, y, z+.006],
                         Rotation.from_matrix(axis).as_rotvec(), .4*q[2]]

        fit = least_squares(residual, self.robot["rest_q"],
                            bounds=self.model.jnt_range[:7].T, gtol=1.e-10)
        if np.linalg.norm(fit.fun) > 1.e-5:
            raise ValueError(f"unreachable hammer grasp {fit.fun}")
        return fit.x

    def _aim(self, advance):
        # Offset compensates for clearance in the profiled jaw inserts.
        x, y, z = self.centre
        return self._ik(x-self.local[2]+self.grip, y, z-self.local[0]-advance+.0015)

    def _target(self, t, observed_contact):
        if t < self.start:
            i = np.searchsorted(self.times, t, side="right") - 1
            return _blend(t, self.times[i], self.times[i+1], self.goals[i], self.goals[i+1])
        if not self.task["strike_enabled"]:
            return self.top, np.zeros(7)
        count = int((t-self.start+1.e-9) / self.period)
        if count >= self.task["strokes"]:
            return self.top, np.zeros(7)
        if count > self.turn:
            self.turn = count
            self.contact_q = None
            self.before = self.top
            centre = self._aim(self.data.qpos[-1])
            self.down = centre + self.task["follow_through_rad"]*self.swing
            self.top = centre - self.task["windup_rad"]*self.swing
        offset = self.start + self.turn*self.period
        elapsed = t - offset
        if observed_contact >= offset and self.contact_q is None:
            self.contact_q = self.data.qpos[:7].copy()
            self.touch = observed_contact - offset
        # Stop pushing as soon as the cap loads the face. Return the arm from
        # its actual joint state. The hand and hammer still move by contact.
        if self.contact_q is not None:
            return _blend(elapsed, self.touch, self.period, self.contact_q, self.top)
        if elapsed < self.fall:
            return _blend(elapsed, 0., self.fall, self.before, self.down)
        return _blend(elapsed, self.fall, self.period, self.down, self.top)

    def apply(self, t, observed_contact):
        q, qd = self._target(t, observed_contact)
        d = self.data
        torque = d.qfrc_bias[:7] + self.kp*(q-d.qpos[:7]) + self.kd*(qd-d.qvel[:7])
        d.qfrc_applied[:7] = np.clip(torque, -self.limits, self.limits)
        gap, rate = _blend(t, .74, 1.05, self.open, self.closed)
        effort = 5200*(gap-d.qpos[7:9]) + 42*(rate-d.qvel[7:9])
        limit = self.robot["finger_force_limit_N"]
        d.qfrc_applied[7:9] = np.clip(effort, -limit, limit)
