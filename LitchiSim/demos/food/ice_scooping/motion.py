"""Task-space references drive only the 58 robot motors."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda_pair import HOME
from litchisim.engine.robot.sharpa_wave import (
    CLOSED,
    GRASP,
    OPEN,
    flange,
    pitch,
    target,
)

from .model import CUP, SCOOP, SCOOP_GRIP, TRAY, N
from .settings import (
    APPROACH,
    ARC,
    BIN_GRASP,
    C_FORCE,
    C_UP,
    C_YAW,
    CUP_GRASP,
    CUP_IK,
    ENTRY,
    FINISH_POS,
    OFFSET,
    PAN_Y,
    SLIDE,
    STOP,
    T_FORCE,
    T_UP,
    TRAY_IK,
    TRAY_Y,
    TRAY_YAW,
    TWEAK,
)

SECONDS = 19.0
LIFT = 5.0
DUMP = -30.0
LEAD = 0.008
FINISH = np.array(FINISH_POS)
ANGLE = -29.0


def turn(degrees):
    return Rotation.from_euler("z", degrees, degrees=True).as_matrix()


def grasp_goal(a, v):
    if a == 0:
        return (
            v[:3],
            Rotation.from_euler("xyz", v[3:6], degrees=True).as_matrix()
            @ turn(OFFSET)
            @ flange(0),
            v[6:],
        )
    x, mat, f = target(a, v[:-1])
    rot = turn(v[-1])
    return v[:3] + rot @ (x - v[:3]), rot @ mat, f


def solve(m, d, jac, a, v):
    """Fit the arm pose to its grasp and set the 22 finger joints."""
    x, mat, f = grasp_goal(a, v)
    l = m.body(f"a{a}_panda_link8").id
    s = slice(29 * a, 29 * a + 7)
    d.qpos[s.stop : s.stop + 22] = f
    for _ in range(70):
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        err = np.r_[
            x - d.xpos[l],
            Rotation.from_matrix(mat @ d.xmat[l].reshape(3, 3).T).as_rotvec(),
        ]
        if np.linalg.norm(err) < 1.0e-6:
            break
        mj.mj_jacBody(m, d, jac[:3], jac[3:], l)
        j = jac[:, s]
        delta = j.T @ np.linalg.solve(j @ j.T + 1.0e-5 * np.eye(6), err)
        d.qpos[s] = np.clip(
            d.qpos[s] + delta * min(1.0, 0.22 / (abs(delta).max() + 1.0e-9)),
            *(m.jnt_range[s] + [0.004, -0.004]).T,
        )
    return np.linalg.norm(err)


def targets(grasp=True, release=False, tip=True):
    left, right = [], []

    def key(t, pos, deg=0, hand=CLOSED, up=0):
        yaw = ANGLE if (t <= 1.95 or t >= 13.65) else 0.0
        pose = pos + turn(yaw) @ pitch(deg) @ SCOOP_GRIP + np.array([0.0, 0.0, up])
        right.append((t, np.r_[pose, deg, OPEN if not grasp else hand, yaw]))

    pivot = np.array([0.156, 0.0, 0.0])
    tray = TRAY + pivot - pitch(LIFT) @ pivot
    poses = (BIN_GRASP, CUP_GRASP)

    def robot(t, p, kind, force=0.0, delta=(0.0, 0.0, 0.0), angle=0.0):
        asset = poses[kind]
        r = pitch(angle) @ turn(C_YAW if kind else TRAY_YAW)
        shift = np.array([0.0, 0.0, 0.0] if kind else [-0.1535, TRAY_Y, 0])
        pos = p + r @ (asset["pose"][:3] * 0.001) + pitch(angle) @ shift + delta
        eul = (
            Rotation.from_matrix(r)
            * Rotation.from_euler("xyz", asset["pose"][3:], degrees=True)
        ).as_euler("xyz", degrees=True)
        if not grasp:
            force = -1.0
        joints = asset["touch"] + (
            asset["off"] * force
            if force >= 0
            else -force * (asset["op"] - asset["touch"])
        )
        left.append((t, np.r_[pos, eul, joints]))

    for t, gr, up in [
        (0, -1, 0.094),
        (0.69, -1, 0.0),
        (1.0, 0.0, 0.0),
        (1.32, T_FORCE, 0.0),
        (3.6, T_FORCE, 0.0),
    ]:
        robot(t, TRAY, 0, gr, [0.0, 0.0, up])
    for t in (4.22, 5.45):
        robot(t, tray, 0, T_FORCE, [0, 0, T_UP], LIFT)
    for t, gr, up in [
        (6.05, T_FORCE, 0.0),
        (6.26, 0.0, 0.0),
        (6.53, -1, 0.0),
        (6.95, -1, 0.095),
    ]:
        robot(t, TRAY, 0, gr, [0.0, 0.0, up])
    robot(7.93, CUP, 1, -1, [0.0, 0.0, 0.122])
    robot(8.42, CUP, 1, -1)
    robot(8.73, CUP, 1, 0.0)
    robot(9.0, CUP, 1, C_FORCE)
    robot(9.54, CUP, 1, C_FORCE, [0.0, 0.0, 0.116 + C_UP])
    robot(10.35, FINISH, 1, C_FORCE, TWEAK)
    robot(12.34, FINISH, 1, C_FORCE, TWEAK)
    robot(13.12, CUP, 1, C_FORCE, [0.0, 0.0, 0.116 + C_UP])
    robot(13.65, CUP, 1, C_FORCE)
    robot(13.89, CUP, 1, 0.0)
    robot(14.26, CUP, 1, -1)
    robot(14.95, CUP, 1, -1, [0.0, 0.0, 0.133])

    key(0, SCOOP, hand=OPEN, up=0.085)
    key(0.65, SCOOP, hand=OPEN)
    key(1.02, SCOOP, hand=GRASP)
    key(1.26, SCOOP)
    key(1.95, SCOOP, up=0.105)
    key(2.90, TRAY + [ENTRY + 0.012, PAN_Y, 0.090], APPROACH)
    key(3.42, TRAY + [ENTRY, PAN_Y, LEAD], APPROACH)
    key(3.65, TRAY + [ENTRY, PAN_Y, LEAD], APPROACH)
    key(
        4.22,
        tray + pitch(LIFT) @ [ENTRY + 0.38 * (STOP - ENTRY), PAN_Y, LEAD],
        LIFT + SLIDE,
    )
    key(4.92, tray + pitch(LIFT) @ [STOP, PAN_Y, LEAD], LIFT - 1.0)
    key(5.10, tray + pitch(LIFT) @ [STOP, PAN_Y, LEAD], LIFT)
    key(5.50, TRAY + [-0.121, PAN_Y, 0.094], 10.0)
    key(6.25, TRAY + [-0.045, 0, 0.146], 9.0)
    key(7.20, TRAY + [-0.034, 0, 0.161], 9.0)
    key(8.32, TRAY + [-0.034, 0, 0.161], 9.0)
    key(9.91, TRAY + [-0.034, 0, 0.222], 9.0)
    lip = FINISH + [0.027, 0.0, 0.142]
    key(10.57, lip, 8.0)
    key(10.88, lip, 1.0 if tip else 8.0)
    key(11.64, lip, DUMP if tip else 8.0)
    key(12.11, lip, DUMP if tip else 8.0)
    key(12.65, TRAY + [0.032, 0, 0.258], -5.0 if tip else 4.0)
    key(13.02, TRAY + [0.104, 0, 0.161], 0.0)
    key(13.65, SCOOP, up=0.089)
    key(14.05, SCOOP)
    key(14.23, SCOOP, hand=GRASP)
    key(14.58, SCOOP, hand=OPEN)
    key(15.0, SCOOP, hand=OPEN, up=0.080)
    if release:
        for t, p in right:
            if t >= 7.2:
                p[4:-1] = OPEN
    return [
        PchipInterpolator(
            [
                0.0,
                *[
                    0.16
                    + t
                    + np.clip(t - 6.95, 0.0, 0.98) * 0.60
                    + max(0.0, t - 10.0) * 0.5
                    for t, p in path
                ],
                SECONDS,
            ],
            [path[0][1], *[p for t, p in path], path[-1][1]],
        )
        for path in (left, right)
    ]


def plan(m, hz, **options):
    d = mj.MjData(m)
    d.qpos[:7] = d.qpos[29:36] = HOME
    jac = np.zeros((6, m.nv))
    paths = targets(**options)
    times = np.arange(round(SECONDS * 50) + 1) / 50.0
    q = []
    d.qpos[:7] = TRAY_IK
    second = CUP_IK
    j0, j1 = 356, 434
    for t in times:
        for a, path in enumerate(paths):
            if a == 0:
                if j0 < len(q) < j1:
                    continue
                if len(q) == j1:
                    d.qpos[:7] = second
            err = solve(m, d, jac, a, path(t))
            if err > 1.0e-4:
                raise ValueError(
                    f"IK {a} at {t}, {err:.6f}, {d.qpos[29 * a : 29 * a + 7]}"
                )
        q.append(d.qpos[:N].copy())
    q = np.array(q)
    q[j0:j1, :29] = PchipInterpolator(
        times[[j0 - 1, j0, j1, j1 + 1]], q[[j0 - 1, j0, j1, j1 + 1], :29]
    )(times[j0:j1])
    # Arch the unloaded hand above the tumbler through the turnover.
    u = (times[j0:j1] - times[j0]) / (times[j1] - times[j0])
    q[j0:j1, :7] += np.sin(np.pi * u)[:, None] ** 2 * np.array(ARC)
    ref = CubicSpline(times, q)
    u = np.arange(round(SECONDS * hz)) / hz
    return np.c_[ref(u), ref(u, 1)]
