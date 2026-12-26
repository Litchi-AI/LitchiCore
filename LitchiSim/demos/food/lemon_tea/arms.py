"""Franka and Wuji kinematics. IK builds joint references once, outside the rollout."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R

from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_pair import HOME

from ..meat_transfer.model import build as assemble
from ..meat_transfer.model import fingers
from .motion import END, FPS, HZ, TABLE, choreograph, interpolate

BASE = [(-0.009777, 0.848566, -94.522052), (0.2372, -0.6206, 92.8148)]
right = np.array([0.206727, 0.425994, 0.8807911554023462])
MOUNT = [
    (
        R.align_vectors(-right, [0.0, 0.0, 1.0])[0]
        * R.from_euler("z", 66.626934, degrees=True)
    ).as_matrix(),
    (
        R.from_euler("zx", [-64.853, 180.0], degrees=True)
        * R.from_euler("y", -38.3252, degrees=True)
    ).as_matrix(),
]


def build(base=BASE, mount=MOUNT):
    m, art, _ = assemble()
    for a, (x, y, angle) in enumerate(base):
        b = m.body(f"a{a}_panda_link0")
        b.pos[:] = (x, y, TABLE + 0.022)
        b.quat[:] = np.roll(R.from_euler("z", angle, degrees=True).as_quat(), 1)
        m.body(f"palm{a}").quat[:] = np.roll(R.from_matrix(mount[a]).inv().as_quat(), 1)
    return m, art


def ik(m, poses, a, times, seed=HOME):
    d = mj.MjData(m)
    sl = slice(a * 27, a * 27 + 7)
    d.qpos[sl] = seed
    j = m.body(f"palm{a}").id
    jac = np.zeros((6, m.nv))
    out = np.empty((len(times), 7))
    points, rots, _ = interpolate(poses, times)
    low, high = (m.jnt_range[sl] + [0.008, -0.008]).T
    for k, (x, r) in enumerate(zip(points, rots)):
        for _ in range(120):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            pos = d.xpos[j]
            err = np.concatenate(
                (x - pos, R.from_matrix(r @ d.xmat[j].reshape(3, 3).T).as_rotvec())
            )
            if err @ err < 2.5e-14:
                break
            mj.mj_jac(m, d, jac[:3], jac[3:], pos, j)
            J = jac[:, sl]
            delta = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), err)
            delta *= min(1.0, 0.21 / (1e-12 + abs(delta).max()))
            d.qpos[sl] = np.clip(d.qpos[sl] + delta, low, high)
        else:
            raise ValueError(
                f"Arm {a} at {times[k]:.3f} s, joint limits {d.qpos[sl]} residual {err}"
            )
        out[k] = d.qpos[sl]
    return out


def plan(m, **kw):
    times = np.arange(round(END * FPS) + 1) / FPS
    grid = choreograph(**kw)
    result = [ik(m, poses, a, times) for a, poses in enumerate(grid)]
    spline = CubicSpline(times, np.column_stack(result))
    t = np.arange(round(END * HZ) + 1) / HZ
    close = [interpolate(p, t)[2] for p in grid]
    desired = np.column_stack([spline(t), *close])
    # Slow the common clock for both wrists if either arm reaches a speed limit.
    limits = np.tile([2.175] * 4 + [2.61] * 3, 2)
    rate = np.maximum(1.0, np.max(abs(spline(t, 1)) / (0.94 * limits), axis=1))
    time = np.r_[0.0, np.cumsum((rate[1:] + rate[:-1]) * 0.5 / HZ)]
    count = int(np.ceil(time[-1] * FPS)) * (HZ // FPS)
    wall = np.arange(count + 1) / HZ
    return np.column_stack([np.interp(wall, time, x) for x in (*desired.T, t)]).astype(
        "f"
    )


# Positions of the left digits at the start and end of the grasp. The
# five distal capsules are fitted to the outside of the cylindrical glass.
REACH = [
    0.42802,
    -1.25059,
    1.555,
    1.555,
    -0.4364,
    0.00123,
    0.77081,
    0.00252,
    -0.29506,
    -0.13417,
    0.60566,
    -0.0017,
    -0.32316,
    -0.22494,
    0.5421,
    0.05987,
    -0.35445,
    -0.31671,
    0.4493,
    0.14159,
]
CLOSE = [
    0.50902,
    -1.09072,
    1.555,
    1.555,
    -0.1844,
    -0.01838,
    0.89697,
    0.05192,
    -0.00211,
    -0.14434,
    0.74943,
    0.05464,
    -0.09756,
    -0.22613,
    0.65547,
    0.1039,
    -0.22561,
    -0.31469,
    0.5179,
    0.16927,
]


def postures(m):
    from ..meat_transfer.motion import initialize

    d = mj.MjData(m)
    initialize(m, d, np.asarray(HOME * 2))
    return np.array([hand.OPEN, d.qpos[7:27]]), np.array(
        [fingers(m)[1, 20:], REACH, CLOSE]
    )


def frames(m):
    """Fixed joint frames and a lookup table of palm-relative fingertip poses."""
    chain = []
    for a in range(2):
        j = m.body(f"palm{a}").id
        chain.extend(range(j - 9, j + 1))
    links = np.c_[m.body_pos[chain], m.body_quat[chain][:, [1, 2, 3, 0]]]
    d = mj.MjData(m)
    names = ["thumb", "index_finger", "middle_finger", "ring_finger", "pinky"]
    ids = [m.body("r_" + name + "_distal").id for name in names]
    j = m.body("palm1").id
    post = postures(m)[1]
    out = []
    for v in np.linspace(0.0, 2.0, 161):
        k = min(int(v), 1)
        d.qpos[34:54] = post[k] + (v - k) * (post[k + 1] - post[k])
        mj.mj_kinematics(m, d)
        rot = d.xmat[j].reshape(3, 3)
        p = (d.xpos[ids] - d.xpos[j]) @ rot
        r = R.from_matrix(rot.T @ d.xmat[ids].reshape(-1, 3, 3))
        out.extend(np.c_[p, r.as_quat()])
    return links, np.array(out)
