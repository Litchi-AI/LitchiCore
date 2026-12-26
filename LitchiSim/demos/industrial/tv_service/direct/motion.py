"""Open-loop wrist poses computed before stepping, no object tracking or constraints at runtime."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from litchisim.engine.robot import sharpa_wave as wave

from .model import DOCK, HANDLE, S

OPEN = np.array(
    [
        0.6927,
        -0.2426,
        1.3783,
        0.1237,
        1.0987,
        -0.1104,
        -0.0228,
        1.503,
        0.6045,
        -0.0586,
        0.0037,
        1.5098,
        0.6248,
        -0.1091,
        0.0192,
        1.4077,
        0.6929,
        0.2438,
        -0.144,
        0.1866,
        1.1805,
        0.9856,
    ]
)
GRIP = np.array(
    [
        0.8374,
        -0.0964,
        1.3783,
        0.0039,
        0.8135,
        -0.0841,
        -0.0269,
        1.597,
        0.6496,
        -0.0237,
        0.0047,
        1.5979,
        0.6657,
        -0.0892,
        0.0223,
        1.5066,
        0.7436,
        0.2438,
        -0.1371,
        0.2132,
        1.2912,
        1.0534,
    ]
)
FIT = GRIP.copy()
GRIP += np.array(
    [
        0,
        0.011,
        -0.021,
        0.011,
        -0.017,
        0.010,
        0,
        0.018,
        0.006,
        0.007,
        0,
        0.012,
        0.004,
        0.004,
        0,
        0.007,
        0.002,
        0,
        0.0015,
        0,
        0.003,
        0.001,
    ]
)
EDGE = 0.035


def target(a, z, y, theta, out, extension=0.0, roll=0.0, yaw=0.0):
    s = 2 * a - 1
    R = wave.rx(theta)
    hand = R @ np.diag([-s, s, -1.0]) @ wave.rot("y", np.deg2rad(roll))
    x = np.array([0.0, y, z]) + R @ np.array(
        [s * (S + EDGE + out), -0.003, 0.14518 + extension]
    )
    return x, hand @ wave.rz(-yaw)


def solve(m, d, jac, a, x, r, seed=None, iterations=100, tol=2e-7):
    s = slice(29 * a, 29 * a + 7)
    b = m.body(f"a{a}_panda_link8").id
    lo, hi = (m.jnt_range[s] + [0.025, -0.025]).T
    if seed is not None:
        d.qpos[s] = seed
    for k in range(iterations):
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        vec = np.r_[
            x - d.xpos[b],
            Rotation.from_matrix(r @ d.xmat[b].reshape(3, 3).T).as_rotvec(),
        ]
        e = np.linalg.norm(vec)
        if e <= tol:
            break
        mj.mj_jacBody(m, d, jac[:3], jac[3:], b)
        j = jac[:, s]
        delta = j.T @ np.linalg.solve(j @ j.T + 1.0e-5 * np.eye(6), vec)
        d.qpos[s] = np.clip(
            d.qpos[s] + delta * min(1.0, 0.23 / (abs(delta).max() + 1.0e-9)), lo, hi
        )
    return d.qpos[s].copy(), e


INIT = np.array([0.08282, 0.50409, 0.3664, -2.26633, -1.24775, 1.26567, 1.25719])
END = 18.40


def make_pose(t, nogrip=False, force=1.0, shift=0.0, zoff=0.0, pitch=0.0, lift=0.0):
    # Wrist tracks in metres. Hand actuation is independent from the free workpiece.
    right = [
        [0, 0.16915, 0.163, -90, 0.064, 0],
        [0.18, 0.16915, 0.163, -90, 0.058, 0],
        [0.57, 0.16915, 0.163, -90, 0.0, 0],
        [0.72, 0.16915, 0.163, -90, 0.0, 0.46],
        [0.99, 0.16915, 0.163, -90, 0.0, 1.0],
        [1.08, 0.16915, 0.163, -90, 0.0, 1.0],
        [1.27, 0.1738, 0.163, -89.95, 0.0, 1.0],
        [1.68, 0.253, 0.147, -81, 0.0, 1.0],
        [2.01, 0.275, 0.104, -64.0, 0.0, 1.0],
        [2.55, 0.259, 0.029, -34, 0.0, 1.0],
        [3.15, 0.179, -0.046, -6.0, 0.0, 1.0],
        [3.54, 0.089, -0.065, 0.0, 0.0, 1.0],
        [3.76, 0.0795, -0.065, 0.0, 0.0, 1.0],
        [3.91, 0.076, -0.065, 0, 0.0, 1.0],
        [4.0, 0.076, -0.065, 0, 0.0, 1.0],
        [4.28, 0.076, -0.065, 0, 0.0, 0.0],
        [4.67, 0.076, -0.065, 0, 0.057, 0],
        [4.8, 0.085, -0.065, 0, 0.062, 0],
    ]
    a = np.asarray(right, float)
    a[9:, 1] += zoff
    a[9:, 3] += pitch
    profile = PchipInterpolator(a[:, 0], a[:, 1:])(
        np.minimum(np.minimum(t, END - t), 4.8)
    )
    # Leave the load on the pad, then steady the bezel with the left
    # fingers while the right hand powers the driver. Approach from the
    # same edge as the lift, but close with less preload on the panel.
    brace = [
        [4.8, *right[-1][1:]],
        [6.3, 0.085, -0.065, 0.0, 0.062, 0.0],
        [6.7, 0.0765, -0.065, 0.0, 0.050, 0.0],
        [7.4, 0.0765, -0.065, 0.0, 0.0, 0.0],
        [7.9, 0.0765, -0.065, 0.0, 0.0, 0.90],
        [10.5, 0.0765, -0.065, 0.0, 0.0, 0.90],
        [11.0, 0.0765, -0.065, 0.0, 0.0, 0.0],
        [11.7, 0.0765, -0.065, 0.0, 0.050, 0.0],
        [12.1, 0.085, -0.065, 0.0, 0.062, 0.0],
        [13.6, *right[-1][1:]],
    ]
    service_window = (t > 4.8) & (t < 13.6)
    b = np.asarray(brace)
    b[:, 1] += zoff
    b[:, 3] += pitch
    profile[service_window] = PchipInterpolator(b[:, 0], b[:, 1:])(t[service_window])
    profile[..., 2] += shift
    openness = profile[..., 4:5]
    q = (GRIP - FIT) * force + FIT
    hands = OPEN + (q - OPEN) * openness * (0.0 if nogrip else 1.0)
    return np.c_[profile, hands]


def service(t, side, hand, grip=0.81, dx=0.0, dy=0.0, dz=0.0, tx=0.0, ty=0.0):
    # Right wrist docks from the open side of a horizontal T-handle.
    # All metric coordinates below describe the requested wrist and never enter the object state.
    def pack(x, y, z, c=0.0, gap=0.0, rx=0.0, ry=0.0):
        return [x + 0.045 + gap, y - 0.003, z + HANDLE + 0.14518, c, rx, ry]

    initial = np.array([0.385, -0.068, 0.085 + 0.14518, 0.0, 0.0, 0.0])
    dock = DOCK
    over = dock + [0.0, 0.0, 0.12]
    slot = np.array([0.108 + dx, -0.188 + dy, 0.091 + dz])
    seat = slot + [0.0, 0.0, 0.055]

    def visit(x, c=1.0):
        return pack(*x, c=c, rx=tx, ry=ty)

    knots = [
        [4.8, *initial],
        [5.1, 0.456, -0.102, 0.308, 0.0, 0.0, 0.0],
        [5.63, *pack(*dock, gap=0.07)],
        [6.06, *pack(*dock)],
        [6.44, *pack(*dock, c=1.0)],
        [6.55, *pack(*dock, c=1.0)],
        [6.98, *pack(*over, c=1.0)],
        [7.83, *visit(seat)],
        [8.21, *visit(slot)],
        [8.42, *visit(slot)],
        [9.9, *visit(slot)],
        [10.15, *visit(slot)],
        [10.57, *visit(seat)],
        [11.42, *pack(*over, c=1.0)],
        [11.85, *pack(*dock, c=1.0)],
        [12.01, *pack(*dock, c=1.0)],
        [12.36, *pack(*dock)],
        [12.79, *pack(*dock, gap=0.07)],
        [13.30, 0.456, -0.102, 0.308, 0.0, 0.0, 0.0],
        [13.6, *initial],
    ]
    a = np.asarray(knots)
    rec = PchipInterpolator(a[:, 0], a[:, 1:])(np.clip(t, 4.8, 13.6))
    poses = []
    for i in range(len(t)):
        if side == 0 or t[i] <= 4.8 or t[i] >= 13.6:
            p, r = target(side, *hand[i, :4])
            h = hand[i, 5:]
        else:
            x = rec[i]
            p = x[:3]
            r = Rotation.from_euler("xy", x[4:6], degrees=True).as_matrix() @ np.diag(
                [-1, 1, -1]
            )
            h = OPEN + ((GRIP - FIT) * grip + FIT - OPEN) * x[3]
        poses.append((p, r, h))
    return poses


def plan(m, sp, hz=1000, duration=END, driver=None, **cfg):
    s = np.arange(round(duration * 25) + 1) / 25
    if s[-1] < duration:
        s = np.r_[s, duration]
    ref = make_pose(s, **cfg)
    d = mj.MjData(m)
    jac = np.zeros((6, m.nv))
    for a in (0, 1):
        d.qpos[29 * a : 29 * a + 7] = INIT * (
            [-1, 1, -1, 1, -1, 1, -1] if a else np.ones(7)
        )
    targets = [service(s, a, ref, **(driver or {})) for a in (0, 1)]
    q = []
    for i, z in enumerate(ref):
        for a in (0, 1):
            p, r, h = targets[a][i]
            ans, e = solve(m, d, jac, a, p, r)
            if e > 0.0001:
                raise RuntimeError((i, a, e, z[:4]))
            d.qpos[29 * a + 7 : 29 * a + 29] = h
        q.append(d.qpos[:58].copy())
    tt = np.arange(round(duration * hz) + 1) / hz
    cs = CubicSpline(s, np.asarray(q), bc_type="clamped")
    u = np.c_[cs(tt), cs(tt, 1)]
    print("nominal speed fractions", np.max(abs(u[:, 58:]) / sp).round(4))
    assert np.all(u[:, :58] >= m.jnt_range[:58, 0]) and np.all(
        u[:, :58] <= m.jnt_range[:58, 1]
    )
    return u
