"""Controller in joint space for the offline Newton Warp reference."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from .failure import Toe
from .geometry import GRIP, IK, L0, OPEN, PINCH, R0, SHUT, rot

# Each angle is the intended outward normal of a tangent, in blank coordinates.
# Both wrists contribute to steering and neither is linked to the workpiece.
ANGLES = (38.0, 19.0, 0.0, -19.0, -38.0)
ALPHA = 0.74
BETA = 0.8
RADIUS = 0.041
CENTER = np.array([0.125, 0.006, 0])
BASE = np.array([-0.065, 0.07, 0.145])
STEP = 1.48
ALIGN = 3.10
START = 3.65
END = START + (len(ANGLES) - 1) * STEP
DURATION = round(END + 4.85, 3)
TILT = -55


def pose(side, angle, back=0.0, escape=0.0, yaw=0.0):
    a = np.deg2rad(angle)
    flat = rot("y", np.deg2rad(TILT))
    left = flat @ rot("z", -ALPHA * a)
    line = flat @ rot("z", (1 - ALPHA) * a)
    point = BASE + BETA * (flat - left) @ CENTER
    if side == 0:
        return point, left
    grip = point + left @ CENTER + line @ [RADIUS + escape, -0.137 - back, -0.007]
    return grip, line @ rot("y", np.pi / 2) @ rot("z", yaw)


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 - 15 * u + 6 * u * u)


def sample(t, side, control):
    p = (L0, R0)[side]
    above = p + [0, 0, 0.146]
    grasp = GRIP if not side else PINCH * 0.55 + GRIP * 0.45
    if side == 0 and control == "open-left":
        grasp = OPEN
    hold = grasp if not side or control == "no-squeeze" else SHUT
    hand = grasp
    if side and control != "no-squeeze":
        # Keep both pads in compression when opening for the next stroke.
        p2 = 0.4
        tmove = smooth((t - START - 0.3) / 0.35)
        hand = (1 - tmove) * grasp + tmove * (p2 * PINCH + (1 - p2) * GRIP)
        grasp = hand
    if t < 1.65:
        pinch = smooth((t - 0.60) / 0.3)
        height = 0.09 * (1 - smooth(t / 0.6)) + 0.146 * smooth((t - 1.0) / 0.65)
        return p + [0, 0, height], np.eye(3), OPEN * (1 - pinch) + grasp * pinch
    if t < ALIGN or t >= END + 1.8:
        approach = t < ALIGN
        v = t - END
        u = smooth((t - 1.65) / 1.45) if approach else 1 - smooth((v - 1.8) / 1.3)
        dest, basis = pose(side, ANGLES[0] if approach else ANGLES[-1], 0.068)
        basis = Rotation.from_rotvec(
            u * Rotation.from_matrix(basis).as_rotvec()
        ).as_matrix()
        if not approach and v >= 3.1:
            height = (
                0.146 - 0.141 * smooth((v - 3.1) / 0.7) + 0.09 * smooth((v - 4.1) / 0.5)
            )
            open_frac = smooth((v - 3.8) / 0.3)
            return (
                p + [0, 0, height],
                np.eye(3),
                hand * (1 - open_frac) + OPEN * open_frac,
            )
        return above * (1 - u) + dest * u, basis, hand
    if t < START:
        return *pose(side, ANGLES[0], 0.068 * (1 - smooth((t - ALIGN) / 0.55))), grasp
    i = min(int((t - START + 1e-6) / STEP), len(ANGLES) - 1)
    u = t - START - i * STEP
    last = i == len(ANGLES) - 1
    angle = ANGLES[i]
    close = 0.72 * smooth(u / 0.39) * (1 - smooth((u - 0.42) / 0.50))
    yaw = 0.060 * smooth((u - 0.20) / 0.25) * (1 - smooth((u - 0.49) / 0.39))
    escape = 0.011 * smooth((u - 0.20) / 0.29)
    back = 0.0
    if last:
        back = 0.068 * smooth((u - 0.88) / 0.69)
        escape *= 1 - smooth((u - 0.99) / 0.72)
    else:
        move = smooth((u - 0.81) / (STEP - 0.88))
        angle += (ANGLES[i + 1] - angle) * move
        back = 0.004 * smooth((u - 0.5) / 0.4) * (1 - move)
        escape *= 1 - smooth((u - 0.85) / (STEP - 0.89))
    return *pose(side, angle, back, escape, yaw), grasp * (1 - close) + hold * close


def profile(m, side, control="default"):
    ik = IK(m, side)
    seed = None
    vals = []
    times = np.arange(0, DURATION + 0.00001, 0.025)
    for t in times:
        point, R, fingers = sample(t, side, control)
        try:
            seed = ik.solve(point, R, seed)
        except RuntimeError as e:
            raise RuntimeError(f"t={t} " + str(e))
        if side == 0 and control == "drop" and t > 1.62:
            f = np.clip((t - 1.62) / 0.18, 0, 1)
            fingers = (1 - f) * fingers + f * OPEN
        vals.append(np.r_[seed, fingers])
    return times, np.array(vals)


class Follow:
    """Adjust right arm joint targets using measured tip and blank poses.

    Between bites, measure centring error along the cutting direction,
    along the insole normal and across the printed arc. Freeze this correction
    during closing so the blades can stall under load.
    """

    def __init__(self, m):
        self.bias = np.zeros(7)
        self.hinge = m.joint("hinge").qposadr[0]
        self.blank = m.joint("blank").qposadr[0]
        self.pivot = m.body("snips").id
        self.sole = m.body("insole").id
        self.wrist = m.body("right_hand_C_MC").id
        self.gain = 7.0
        self.feed = 0.058
        self.height = -0.008
        self.jac = np.empty((6, m.nv))

    def observe(self, m, d, t, h):
        if t < START + 0.88:
            return
        if t >= END + 0.84:
            self.bias *= max(0.0, 1 - 4 * h * smooth((t - END - 0.84) / 0.13))
            return
        if d.qpos[self.blank + 2] < 0.06:
            return
        u = (
            t
            - START
            - min(int(max(0.0, t - START) / STEP + 1e-5), len(ANGLES) - 1) * STEP
        )
        if 0.10 <= u < 0.88:
            return
        L = d.xmat[self.sole].reshape(3, 3)
        T = L.T @ d.xmat[self.pivot].reshape(3, 3)
        x = L.T @ (d.xpos[self.pivot] - d.xpos[self.sole])
        n = T[:, 2].copy()
        n[2] = 0
        n /= max(np.linalg.norm(n), 1.0e-8)
        tangent = np.array([-n[1], n[0], 0.0])
        a = d.qpos[self.hinge] / 2
        y = T @ [-np.sin(a), np.cos(a), 0.0]
        goal = RADIUS + 0.011 * smooth((u - 0.20) / 0.29)
        if t < END:
            goal -= 0.011 * smooth((u - 0.85) / (STEP - 0.89))
        point = x + self.feed * y - CENTER
        z = point[2]
        if u > 0.83:
            t0 = (u - 0.81) / (STEP - 0.88)
            dz = 0.004 * smooth((u - 0.5) / 0.4) * (1 - smooth(t0))
            point += dz * tangent
        change = (
            (goal - point @ n) * n
            + (-point @ tangent) * tangent
            + [0.0, 0.0, self.height - z]
        )
        change = L @ change
        if self.jac.shape[1] != m.nv:
            self.jac = np.empty((6, m.nv))
        mj.mj_jacBody(m, d, self.jac[:3], self.jac[3:], self.wrist)
        J = self.jac[:, 29:36]
        v = np.clip(change, -0.012, 0.012) * self.gain
        rate = J.T @ np.linalg.solve(
            J @ J.T + np.eye(6) * 0.0005, np.r_[v, [0.0, 0.0, 0.0]]
        )
        self.bias = np.clip(self.bias + np.clip(rate, -1.0, 1.0) * h, -0.13, 0.13)


def run(m, until=DURATION, observe=None, control="default", strength=40000.0, shift=0):
    toe = Toe(m, strength, shift)
    d = mj.MjData(m)
    t, left = profile(m, 0, control)
    _, right = profile(m, 1, control)
    qref = CubicSpline(t, np.hstack((left, right)), axis=0)
    dt = m.opt.timestep
    times = np.arange(0, until, dt)
    qs, vs, acc = [qref(times, i) for i in range(3)]
    d.qpos[:58] = qs[0]
    mjcf.kinematics(m, d)
    arm = np.r_[0:7, 29:36]
    finger = np.r_[7:29, 36:58]
    armmax = np.tile([87] * 4 + [12] * 3, 2)
    # Independent impedance drives. Only the robot links receive torques.
    fg = np.tile([42, 44, 28, 17, 16] + [20, 14, 10, 8] * 3 + [9, 20, 14, 10, 8], 2)
    kd = 1.5 * np.sqrt(fg * m.dof_armature[finger])
    forces = np.empty(m.nv)
    qdd = np.zeros(m.nv)
    frames = []
    loop = Follow(m)
    sample_rate = round(0.002 / dt)
    for i, t in enumerate(times):
        if i % round(0.020 / dt) == 0:
            frames.append(d.qpos.copy())
        err = qs[i] - d.qpos[:58]
        if i % sample_rate == 0:
            loop.observe(m, d, t, sample_rate * dt)
        err[29:36] += loop.bias
        ed = vs[i] - d.qvel[:58]
        qdd[arm] = acc[i, arm] + 6400 * err[arm] + 145 * ed[arm]
        mj.mj_mulM(m, d, forces, qdd)
        d.qfrc_applied[arm] = np.clip(
            forces[arm] + d.qfrc_bias[arm] + d.qvel[arm], -armmax, armmax
        )
        d.qfrc_applied[finger] = np.clip(
            fg * err[finger] + kd * ed[finger] + d.qfrc_bias[finger], -1.2, 1.2
        )
        mjcf.advance(m, d)
        if observe is not None:
            observe(m, d, t)
        m, d = toe.update(m, d)
        if qdd.size != m.nv:
            forces = np.empty(m.nv)
            qdd = np.zeros(m.nv)
    # Earlier states have no bodies for fragments still attached at that time.
    history = np.zeros((len(frames), m.nq))
    for i, q in enumerate(frames):
        history[i, : len(q)] = q
    return history, toe
