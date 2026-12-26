"""Cartesian threading reference, converted to an arm reference at setup."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot import panda_grasp as hand

from .model import targets

HZ = 1000
HOME = [0.0, -0.45, 0.0, -2.32, 0.0, 1.87, 0.7854]
WRIST = Rotation.from_rotvec([-0.234419, 0.0036487, 0.70851535]).as_matrix()
REFLECT = np.diag([-1.0, 1.0, 1.0])
CENTER = np.array([-0.00972846, 0.0058416, -0.01414248])


def start(pa, pb, extra=0):
    guides = np.array(
        [
            pa,
            [-0.230, 0, 0.145],
            [-0.230, 0, 0.021],
            [0.230, 0, 0.021],
            [0.230, 0, 0.145],
            pb,
        ]
    )
    l = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(guides, axis=0), axis=1))]
    s = (l[-1] + extra) / 119.0
    points = np.array([np.interp((np.arange(128) - 4) * s, l, v) for v in guides.T]).T
    for k in range(4):
        points[k] = points[4] + (pa - guides[1]) / l[1] * (4 - k) * s
        points[127 - k] = points[123] + (pb - guides[4]) / (l[-1] - l[-2]) * (4 - k) * s
    return points, s


def path(
    turns=2,
    wide=0.216,
    seat=0.177,
    lift=0.675,
    ls=0.135,
    ht=0.305,
    ys=-0.16,
    rs=0.122,
    rh=0.43,
    op=0.14,
    dx=0.018,
    sy=0.044,
    dz=0.155,
    span=0.135,
    pretake=0.31,
    dy=0.002,
    dl=0.012,
    skip=False,
    drop=False,
):
    left = [-ls, ys, ht, 1.0]
    right = [rs, op, rh, 1.0]
    frames = [[0, *left, *right], [0.4, *left, *right]]
    u = 0.4
    # Put down the live end. Cross the raised strand above it while
    # the gripper is clear, then pinch the fallen end from the far side.
    for _ in range(turns):
        neg = [-ls, ys, ht + dl, 1.0]
        pos = [-ls, -ys, ht + dl, 1.0]
        mid = [-ls, 0.0, ht + 0.054 + dl, 1.0]
        put = [dx, dy, dz]
        pick = [dx + 0.005, dy + 0.012, 0.1545]
        frames.extend(
            [
                [u + 0.7, *neg, dx, 0.116, 0.276, 1.0],
                [u + 1.53, *neg, *put, 1.0],
                [u + 1.8, *neg, *put, 1.0],
                [u + 2.03, *neg, *put, 0.0],
                [u + 2.93, *neg, dx, dy, 0.327, 0.0],
                [u + 3.85, *mid, dx, dy, 0.35, 0.0],
                [u + 4.77, *pos, dx, dy, 0.327, 0.0],
                [u + 5.71, *pos, *pick, 0.0],
                [u + 5.98, *pos, *pick, 1.0],
                [u + 6.15, *pos, *pick, 1.0],
                [u + 7.06, *pos, dx, -0.119, 0.26, 1.0],
                [u + 7.84, *mid, dx, -0.12, 0.386, 1.0],
                [u + 8.7, *neg, dx, 0.043, 0.37, 1.0],
            ]
        )
        u += 8.7
    if skip:
        frames = frames[:2] + [[u, *left, *right]]
    frames.extend(
        [
            # Seat the knot diagonally across the print, then bring the grips
            # back over the stack before applying the lifting load.
            [u + 0.75, -0.15, -0.054, 0.295, 1.0, 0.163, 0.008, 0.27, 1.0],
            [u + 1.7, -wide, -0.014, seat, 1.0, wide, -0.097, seat, 1.0],
            [u + 2.26, -wide, -0.014, seat, 1.0, wide, -0.097, seat, 1.0],
            [
                u + 3.08,
                -wide + 0.022,
                -sy,
                pretake,
                1.0,
                wide - 0.022,
                sy,
                pretake,
                1.0,
            ],
            [
                u + 3.52,
                -wide + 0.022,
                -sy,
                pretake,
                1.0,
                wide - 0.022,
                sy,
                pretake,
                1.0,
            ],
            # Raise both loaded ends. Ease the hands in as the slack comes out.
            [u + 4.51, -wide + 0.042, -sy, 0.364, 1.0, wide - 0.042, sy, 0.364, 1.0],
            [u + 6.4, -span, -sy, lift, 1.0, span, sy, lift, 1.0],
            [u + 8.6, -span, -sy, lift, 1.0, span, sy, lift, 1.0],
        ]
    )
    a = np.array(frames)
    th = np.linspace(0, a[-1, 0], round(a[-1, 0] * 1000) + 1)
    ref = PchipInterpolator(a[:, 0], a[:, 1:])(th)
    if drop:
        # Open both hands in flight without changing the arm reference.
        phase = np.clip((th - (u + 6.17)) / 0.20, 0.0, 1.0)
        ref[:, 3::4] *= (1.0 - phase * phase * (3.0 - 2.0 * phase))[:, None]
    return ref


def frames(langle=15, rangle=0):
    a = Rotation.from_euler("y", [[-langle], [rangle]], degrees=True).as_matrix()
    return a @ np.array([WRIST, REFLECT @ WRIST @ REFLECT]), np.einsum(
        "nij,nj->ni", a, [CENTER, REFLECT @ CENTER]
    )


def plan(m, samples, langle=15, rangle=0, stride=20):
    d = mj.MjData(m)
    d.qpos[hand.JOINTS] = HOME * 2
    jac = np.zeros((6, m.nv))
    points = []
    time = np.unique(np.r_[np.arange(0, len(samples), stride), len(samples) - 1]) / HZ
    rot, offsets = frames(langle, rangle)
    for t in time:
        k = round(t * HZ)
        h = samples[k, 3::4]
        pos = samples[k].reshape(2, 4)[:, :3] + offsets
        for _ in range(70):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            err = 0.0
            for a in range(2):
                b = m.body(f"palm{a}").id
                p = d.xpos[b]
                r = d.xmat[b].reshape(3, 3)
                delta = np.r_[
                    pos[a] - p, Rotation.from_matrix(rot[a] @ r.T).as_rotvec()
                ]
                err = max(err, np.linalg.norm(delta))
                mj.mj_jac(m, d, jac[:3], jac[3:], p, b)
                sl = slice(27 * a, 27 * a + 7)
                J = jac[:, sl]
                dq = J.T @ np.linalg.solve(J @ J.T + 1.0e-6 * np.eye(6), delta)
                d.qpos[sl] += dq * min(1.0, 0.22 / (1.0e-8 + abs(dq).max()))
                d.qpos[sl] = np.clip(d.qpos[sl], *(m.jnt_range[sl] + [0.006, -0.006]).T)
            if err < 1.0e-7:
                break
        if err > 2.0e-5:
            raise ValueError(f"IK residual {err} at {t} s: {d.qpos[hand.JOINTS]}")
        points.append(np.r_[d.qpos[hand.JOINTS], h])
    spline = CubicSpline(time, points)
    t = np.arange(len(samples) - 1) / HZ
    x = spline(t)
    velocity = spline(t, 1)[:, :14]
    return np.c_[x[:, :14], velocity, x[:, 14:]]


def contacts(m, reference, samples, load=6.0):
    """Fit the compliant sensor points to the calibrated pinch posture."""
    d = mj.MjData(m)
    pose = targets(m)
    d.qpos[hand.JOINTS] = reference[0, :14]
    d.qpos[hand.DIGITS] = pose[1]
    mjcf.kinematics(m, d)
    jac = np.empty((3, m.nv))
    stiffness = np.array([20.0, 9.0, 9.0, 9.0])
    ids = []
    loc = []
    initial = pose[1].copy()
    for a, side in enumerate(("l", "r")):
        for index, name in enumerate(("thumb", "index_finger")):
            s = 2 * index - 1
            b = m.body(f"{side}_{name}_distal").id
            center = samples[0, 4 * a : 4 * a + 3]
            p = center + np.array([0.0, s * 0.00155, 0.0])
            ids.append(b)
            loc.append(d.xmat[b].reshape(3, 3).T @ (p - d.xpos[b]))
            mj.mj_jac(m, d, jac, None, p, b)
            j = 7 + 27 * a + 4 * index
            mat = jac[:, j : j + 4]
            offset = mat[1] * (s * 0.00175 / np.dot(mat[1], mat[1]))
            c = slice(j - 7 * (a + 1), j - 7 * (a + 1) + 4)
            initial[c] += offset
            pose[1, c] = initial[c] - s * load * mat[1] / stiffness
    return (
        ids,
        loc,
        np.clip(initial, *(m.jnt_range[hand.DIGITS] + [0.001, -0.001]).T),
        pose,
    )


def aiming(m, ref):
    """Translational wrist Jacobian inverse at the pickup posture."""
    d = mj.MjData(m)
    d.qpos[hand.JOINTS] = ref[6110, :14]
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    jac = np.empty((6, m.nv))
    b = m.body("palm1").id
    mj.mj_jac(m, d, jac[:3], jac[3:], d.xpos[b], b)
    return np.linalg.pinv(jac[:, 27:34])[:, :3].copy()
