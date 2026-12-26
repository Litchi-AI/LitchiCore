"""Shovel beats, the two-hand grip and the dual-FR3 joint trajectory.

The shovel's planned pose is a chain of beats (push, scoop, carry, tip, return). Each beat
is a set of offsets from the start pose (blade flat on the paving at the snow edge); between
beats the offsets follow a quintic smootherstep, so every beat starts and ends at rest.
Both hand TCPs are rigid grips on the shovel (``shovel.grip_frame``); IK solves the arms at
``ik_rate`` Hz and the robot replays the joint samples with Catmull-Rom interpolation. The
shovel that touches the snow is then placed from the right hand's forward kinematics, as in
the scissors_cutting demo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from .shovel import ShovelSpec, grip_frame

# FR3 joint velocity limits (rad/s), Franka FR3 datasheet.
FR3_QD_MAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
BEAT_KEYS = ("dx", "dy", "dz", "yaw_deg", "pitch_deg", "roll_deg")


def _smooth(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


@dataclass(frozen=True)
class Beats:
    times: np.ndarray        # (B,)
    values: np.ndarray       # (B, 6) offsets in BEAT_KEYS order

    @classmethod
    def from_cfg(cls, beats: list[dict]) -> "Beats":
        times = np.array([float(b["t"]) for b in beats])
        if np.any(np.diff(times) <= 0.0):
            raise ValueError("shovel_snow: motion.beats times must increase")
        values = np.array([[float(b.get(k, 0.0)) for k in BEAT_KEYS] for b in beats])
        return cls(times, values)

    def offsets(self, t: float) -> np.ndarray:
        i = int(np.searchsorted(self.times, t, side="right")) - 1
        if i < 0:
            return self.values[0]
        if i >= len(self.times) - 1:
            return self.values[-1]
        u = _smooth((t - self.times[i]) / (self.times[i + 1] - self.times[i]))
        return self.values[i] + u * (self.values[i + 1] - self.values[i])


class ShovelPlan:
    """World pose of the shovel frame for a beat offset vector."""

    def __init__(self, spec: ShovelSpec, motion: dict):
        self.spec = spec
        lip = motion["lip_start"]
        self.lip0 = np.array([float(lip[0]), float(lip[1]), float(motion.get("blade_gap", 0.002))])
        self.yaw0 = float(motion.get("yaw_deg", 0.0))
        self.beats = Beats.from_cfg(motion["beats"])
        self.roll_pivot = spec.shaft_point(spec.lower_grip_s)

    def pose_from_offsets(self, o: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Offsets dx/dy are along/left of the start heading (``yaw_deg``); pitch about the lip line,
        roll about the shaft through the lower grip."""
        dx, dy, dz, yaw, pitch, roll = o
        R_tilt = Rotation.from_euler("ZY", (self.yaw0 + yaw, pitch), degrees=True)
        R_roll = Rotation.from_rotvec(math.radians(roll) * self.spec.shaft_dir)
        R = (R_tilt * R_roll).as_matrix()
        q = self.roll_pivot
        step = Rotation.from_euler("z", self.yaw0, degrees=True).apply((dx, dy, dz))
        p = self.lip0 + step + R_tilt.apply(q - R_roll.apply(q))
        return p, R

    def pose(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        return self.pose_from_offsets(self.beats.offsets(t))

    @property
    def duration(self) -> float:
        return float(self.beats.times[-1])


def grips(spec: ShovelSpec, grip_cfg: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """TCP poses (shovel frame) of the right hand on the shaft and the left hand on the D-grip."""
    axis = grip_cfg["axis_in_tcp"]
    r, l = grip_cfg["right"], grip_cfg["left"]
    return {
        "right": grip_frame(spec.shaft_point(spec.lower_grip_s), spec.shaft_dir,
                            float(r["roll_deg"]), bool(r.get("flip", False)), axis),
        "left": grip_frame(spec.crossbar_center, (0.0, 1.0, 0.0),
                           float(l["roll_deg"]), bool(l.get("flip", False)), axis),
    }


def compose(p, R, local):
    lp, lR = local
    return p + R @ lp, R @ lR


def tcp_pose(p, R) -> np.ndarray:
    return np.concatenate((p, Rotation.from_matrix(R).as_quat()))


def joint_margin(kin, q: np.ndarray, side: str) -> np.ndarray:
    lo = kin._left_lo if side == "left" else kin._right_lo
    hi = kin._left_hi if side == "left" else kin._right_hi
    return np.minimum(q - lo, hi - q) / (hi - lo)


def centre_joints(kin, side: str, q: np.ndarray, pose: np.ndarray, iters: int = 80, gain: float = 0.02) -> np.ndarray:
    """Use the FR3's redundancy: move ``q`` in the task null space away from its joint limits.

    Damped least squares holds the TCP at ``pose`` while a quartic barrier gradient on the
    normalised joint offsets pushes the joints nearest their limits back towards mid-range.
    """
    import mujoco
    from litchisim.engine.robot.workcell import kinematics as wk

    m, d = kin.carrier, kin.carrier_data
    qadr = kin._left_qadr if side == "left" else kin._right_qadr
    dadr = kin._left_dadr if side == "left" else kin._right_dadr
    lo = kin._left_lo if side == "left" else kin._right_lo
    hi = kin._left_hi if side == "left" else kin._right_hi
    link = kin.left_link8_id if side == "left" else kin.right_link8_id
    hand = Rotation.from_quat(pose[3:])
    p_target = pose[:3] - hand.apply(wk._C_MC_OFFSET + wk._TCP_OFFSET)
    R_target = hand * wk._QZ_PI
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    q = np.asarray(q, float).copy()
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[qadr] = q
        mjcf.kinematics(m, d)
        e = np.concatenate((p_target - d.xpos[link],
                            (R_target * Rotation.from_matrix(d.xmat[link].reshape(3, 3)).inv()).as_rotvec()))
        mujoco.mj_jacBody(m, d, jp, jr, link)
        J = np.concatenate((jp[:, dadr], jr[:, dadr]))
        Jp = J.T @ np.linalg.inv(J @ J.T + 1e-6 * np.eye(6))
        c = (q - mid) / half
        grad = -(c ** 3) / half
        step = Jp @ e + (np.eye(7) - Jp @ J) @ (gain * grad / max(1e-9, float(np.abs(grad).max())))
        q = np.clip(q + step, lo + 1e-3, hi - 1e-3)
    d.qpos[qadr] = q
    mjcf.kinematics(m, d)
    return q


def best_ik(kin, side: str, pose: np.ndarray, seeds, **kw) -> np.ndarray:
    """IK from several seeds, then null-space centring; keep the solution farthest from the limits."""
    solve = kin.solve_left_tcp if side == "left" else kin.solve_right_tcp
    best, score = None, -np.inf
    for seed in seeds:
        try:
            q = centre_joints(kin, side, np.asarray(solve(pose, seed, **kw)), pose)
        except RuntimeError:
            continue
        s = float(joint_margin(kin, q, side).min())
        if s > score:
            best, score = q, s
    if best is None:
        raise RuntimeError(f"shovel_snow: {side} arm cannot reach {np.round(pose[:3], 3)}")
    return best


@dataclass(frozen=True)
class ArmTrajectory:
    times: np.ndarray
    left_q: np.ndarray
    right_q: np.ndarray

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.times) - 1
        u = float(np.clip(t, self.times[0], self.times[-1]) - self.times[0]) / (self.times[1] - self.times[0])
        i = min(int(math.floor(u)), n - 1)
        a = u - i

        def cr(q):
            p0 = q[max(i - 1, 0)]
            p1, p2 = q[i], q[i + 1]
            p3 = q[min(i + 2, n)]
            return 0.5 * (2 * p1 + (-p0 + p2) * a + (2 * p0 - 5 * p1 + 4 * p2 - p3) * a * a
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * a ** 3)
        return cr(self.left_q), cr(self.right_q)


def seed_set(default_q: np.ndarray):
    seeds = [default_q]
    for j1 in (-0.6, 0.0, 0.6):
        for j3 in (-0.6, 0.6):
            q = default_q.copy()
            q[0] += j1
            q[2] += j3
            seeds.append(q)
    return seeds


def plan_arms(kin, plan: ShovelPlan, grip: dict, *, rate: float = 30.0, **ik) -> ArmTrajectory:
    times = np.arange(0.0, plan.duration + 0.5 / rate, 1.0 / rate)
    lq, rq = [], []
    left_seeds, right_seeds = seed_set(kin.default_left_q), seed_set(kin.default_right_q)
    for k, t in enumerate(times):
        p, R = plan.pose(float(t))
        tr = tcp_pose(*compose(p, R, grip["right"]))
        tl = tcp_pose(*compose(p, R, grip["left"]))
        if k == 0:
            r = best_ik(kin, "right", tr, right_seeds, **ik)
            l_ = best_ik(kin, "left", tl, left_seeds, **ik)
        else:
            r = centre_joints(kin, "right", np.asarray(kin.solve_right_tcp(tr, rq[-1], **ik)), tr, iters=20)
            l_ = centre_joints(kin, "left", np.asarray(kin.solve_left_tcp(tl, lq[-1], **ik)), tl, iters=20)
        lq.append(l_)
        rq.append(r)
    return ArmTrajectory(times, np.asarray(lq), np.asarray(rq))


def audit(kin, traj: ArmTrajectory) -> dict:
    """Joint-limit margins and joint speeds over the whole trajectory."""
    dt = traj.times[1] - traj.times[0]
    out = {}
    for side, q in (("left", traj.left_q), ("right", traj.right_q)):
        m = np.array([joint_margin(kin, row, side) for row in q])
        qd = np.abs(np.diff(q, axis=0)) / dt
        out[side] = dict(min_margin=float(m.min()), worst_joint=int(m.min(0).argmin()) + 1,
                         max_speed_ratio=float((qd / FR3_QD_MAX).max()))
    return out


__all__ = ["ArmTrajectory", "Beats", "ShovelPlan", "audit", "compose", "grips", "plan_arms", "tcp_pose"]
