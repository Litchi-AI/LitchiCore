"""Finger opposition targets and bimanual IK for the reference controller."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.sharpa_wave import MOUNT, N, rot

from .model import GLOBE, GRIP, HELD, LEAD, PLANE, SEAT, SOCKET, TILT

# Joint-space solutions for the two cylindrical grasps in Wave model order.
# Each row is thumb, index, middle, ring and little finger.
# Finger IK for the opposed contact points of model.fit_pads.
TOUCH = np.array(
    [
        [
            1.6013152,
            -0.12778713,
            0.28206069,
            -0.23055462,
            0.34028147,
            0.21998252,
            0.13689468,
            1.24000375,
            0.67731941,
            0.01603968,
            0.11840478,
            1.32413957,
            0.75841954,
            -0.0112634,
            0.13677755,
            1.24309527,
            0.72733104,
            0.03380713,
            0.17629464,
            0.09057883,
            1.09528562,
            0.73679495,
        ],
        [
            1.55032584,
            -0.3281,
            0.81094853,
            -0.27734349,
            1.56537753,
            0.11564789,
            0.01905186,
            1.2579616,
            0.70813711,
            0.18667953,
            0.00589318,
            1.22747268,
            0.68437859,
            0.16188685,
            -0.00543485,
            1.14779516,
            0.63485616,
            0.06726086,
            0.09961258,
            0.01619163,
            1.12993401,
            0.5646449,
        ],
    ]
)
OPEN = np.array(
    [
        [
            1.5855192,
            -0.26086413,
            0.39068469,
            -0.20313462,
            0.25669247,
            0.12037852,
            -0.04732032,
            1.27079275,
            0.71398741,
            -0.13909432,
            0.04303478,
            1.31265957,
            0.80879654,
            -0.1330934,
            0.19974455,
            1.16386927,
            0.79988304,
            0.03380713,
            0.08689264,
            0.25147783,
            1.07587962,
            0.74976595,
        ],
        [
            1.45037684,
            -0.3281,
            0.90140753,
            -0.3281,
            1.7243,
            0.02225989,
            0.01726086,
            1.1644116,
            0.67071111,
            0.10395753,
            0.00530418,
            1.12535168,
            0.63950259,
            0.11193985,
            -0.00479885,
            1.01640016,
            0.56628016,
            0.07889886,
            0.06502958,
            0.01755163,
            0.98441101,
            0.4870149,
        ],
    ]
)
# Change in the joint target per millimetre of inward pad travel.
CURL = np.array(
    [
        [
            -0.001613,
            0.004627,
            0.007281,
            0.000954,
            0.00482,
            0.009405,
            0.015612,
            -0.005256,
            -0.004124,
            0.015515,
            0.006378,
            -0.002398,
            -0.004124,
            0.014192,
            -0.006684,
            0.000456,
            -0.00252,
            0.008139,
            0.007339,
            -0.007768,
            -0.000016,
            -0.001501,
        ],
        [
            0.00141,
            0.010327,
            -0.012905,
            0.004103,
            -0.01103,
            0.010431,
            0.000135,
            0.006586,
            0.001803,
            0.009522,
            0.000046,
            0.007358,
            0.002461,
            0.00676,
            -0.000054,
            0.009916,
            0.004505,
            -0.000675,
            0.005456,
            0.000044,
            0.01106,
            0.005338,
        ],
    ]
)
CENTER = np.array([[0.073667, 0.005979, 0.151387], [0.066935, 0.00001, 0.141877]])
RIGHT = rot("z", -0.85) @ np.array([[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]])
START = 4.38
STROKE = 1.5
HOME = np.array(
    [
        [1.72308, 0.36037, -0.70671, -2.23556, -2.63941, 2.53757, 1.33129],
        [0.78542, 0.47432, -0.42306, -2.3698, -1.20052, 1.31341, -0.24775],
    ]
)


def pose(a, spin, offset, retreat, fall=0.0):
    if a:
        mat = RIGHT
        center = offset + [0.0, 0.0, PLANE + GRIP] - mat[:, 0] * retreat
    else:
        mat = rot("z", START - spin) @ np.diag([1.0, -1.0, -1.0]) @ rot("y", -0.673457)
        center = offset + [0.0, 0.0, PLANE + GLOBE + retreat - fall]
    return center - mat @ CENTER[a], mat @ rot("z", -MOUNT[a])


def solve(m, d, a, target, jac):
    k = slice(a * 29, a * 29 + 7)
    link = m.body(f"a{a}_panda_link8").id
    p, r = target
    for _ in range(80):
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        err = np.r_[
            p - d.xpos[link],
            Rotation.from_matrix(r @ d.xmat[link].reshape(3, 3).T).as_rotvec(),
        ]
        if np.linalg.norm(err) < 2.0e-7:
            break
        mj.mj_jacBody(m, d, jac[:3], jac[3:], link)
        j = jac[:, k]
        delta = j.T @ np.linalg.solve(j @ j.T + 1.0e-5 * np.eye(6), err)
        d.qpos[k] = np.clip(
            d.qpos[k] + delta * min(1.0, 0.22 / (abs(delta).max() + 1.0e-9)),
            *(m.jnt_range[k] + [0.004, -0.004]).T,
        )
    return np.linalg.norm(err)


STROKES = 8
EXTRA = (STROKES - 4) * 3.12
SWING = 3.0
RETURN = 7.6
INSPECTION = np.array([0.025, -0.115, 0.21])
HAND_ROLL = 0.55
INSPECT_TILT = 1.2
DURATION = 24.04 + EXTRA + SWING + RETURN
LIFT = 13.8


def trajectory(t, travel, grasp, withdraw=False):
    def move(a, b):
        u = min(1.0, max(0.0, (t - a) / (b - a)))
        return u * u * (3.0 - 2.0 * u)

    progress = move(0.0, 0.88)
    spin = feed = clamp = 0.0
    for i in range(STROKES):
        a = 1.0 + i * 3.12
        turn = move(a + 0.38, a + 1.64)
        spin += STROKE * (turn - (move(a + 1.96, a + 3.12) if i < STROKES - 1 else 0.0))
        feed += turn * travel / STROKES
        clamp += move(a, a + 0.34) - (
            move(a + 1.65, a + 1.96) if i < STROKES - 1 else 0.0
        )
    # Keep the two hands in the same rotating frame until the adapter
    # is upright. Pause the insertion clock during both extra motions.
    t -= EXTRA
    swing = 1.0 - move(12.13, 12.13 + SWING)
    t -= min(SWING, max(0.0, t - 12.13))
    # Withdraw fully before tilting the lamp back. The right hand approaches
    # the side of the housing, braces briefly, then opens before the return.
    look = move(19.44, 19.44 + 2.44) - move(19.44 + RETURN - 2.44, 19.44 + RETURN)
    reach = move(19.64, 21.78) - move(19.44 + RETURN - 2.34, 19.44 + RETURN - 0.20)
    approach = move(21.88, 22.66) - move(19.44 + RETURN - 3.22, 19.44 + RETURN - 2.44)
    check = move(22.66, 22.99) - move(19.44 + RETURN - 3.55, 19.44 + RETURN - 3.22)
    t -= min(RETURN, max(0.0, t - 19.44))
    spin -= 0.15 * move(1.38, 2.64)
    relax = move(22.02, 22.46)
    retract = move(22.52, 23.71)
    # Bring the pins to the clip, then load it slowly through the compliant
    # grasp. On withdrawal reverse the load before clearing the outlet.
    shift = SOCKET * move(14.47, 15.7) + [
        0.0,
        0.0,
        0.035
        + 0.023 * move(LIFT, 14.44)
        - 0.052 * move(15.72, 16.40)
        - 0.0070 * move(16.52, 17.32)
        + 0.007 * move(17.97, 18.76)
        + 0.033 * move(18.78, 19.42)
        - 0.033 * move(20.0, 20.64)
        - 0.0056 * move(20.78, 21.9),
    ]
    # Follow the seat during finger extension to avoid lifting one blade.
    shift -= np.array([0.00155, 0.0, 0.00045]) * (
        move(21.99, 22.15) - move(22.44, 22.74)
    )
    rc = 1.0 - move(12.45, 12.9) + check * 0.84
    lc = clamp - relax
    if not grasp:
        lc = 0.0
    if withdraw:
        loss = 1.0 - move(14.5, 14.87)
        lc *= loss
        rc *= loss
    # Add 0.1 mm of travel for the left index finger as the thread advances.
    curl = CURL * 3.4
    curl[0, 5:9] = CURL[0, 5:9] * 3.5
    fingers = OPEN + np.array([lc, rc])[:, None] * (TOUCH + curl - OPEN)
    wrists = [
        pose(
            0,
            spin,
            shift,
            0.010 * (1.0 - progress) + 0.069 * retract,
            LEAD * feed / (2 * np.pi),
        ),
        pose(1, 0.0, np.zeros(3), 0.062 * move(12.96, 13.74)),
    ]
    # Transform wrist targets only. No kinematic coupling to the assembly.
    origin = np.array([0.0, 0.0, PLANE + GLOBE - SEAT])
    center = (origin + shift) * (1.0 - swing) + HELD * swing
    for a, (p, r) in enumerate(wrists):
        basis = rot("y", -TILT * swing) @ rot("z", HAND_ROLL * swing)
        anchor = origin if a else origin + shift
        base = center if not a else center - (shift - [0.0, 0.0, 0.035]) * (1.0 - swing)
        if not a and look > 0:
            basis = rot("y", -INSPECT_TILT * look) @ rot("z", HAND_ROLL * look)
            base = base * (1.0 - look) + INSPECTION * look
        if a and t > 13.72:
            rest = move(13.72, 15.15)
            pivot = np.array([0.0, 0.0, PLANE + GRIP]) - RIGHT[:, 0] * 0.062
            basis = rot("z", 0.8 * rest)
            base = base + pivot - anchor + np.array([0.166, 0.07, 0.048]) * rest
            anchor = pivot
            if reach > 0.0:
                basis = rot("y", -INSPECT_TILT * reach) @ rot(
                    "z", 0.8 - (0.8 - HAND_ROLL) * reach
                )
                housing = INSPECTION + basis @ np.array([0.0, 0.0, GRIP - GLOBE + SEAT])
                edge = housing - basis @ RIGHT[:, 0] * (0.060 * (1.0 - approach))
                base = base * (1.0 - reach) + edge * reach
        wrists[a] = (base + basis @ (p - anchor), basis @ r)
    return wrists, fingers


def plan(m, hz, travel, grasp=True, withdraw=False, gentle=False):
    d = mj.MjData(m)
    d.qpos[:7], d.qpos[29:36] = HOME
    jac = np.zeros((6, m.nv))
    grid = []
    inverse = []
    goals = []
    for t in np.arange(round(DURATION * 50) + 1) / 50:
        targets, fingers = trajectory(t, travel, grasp, withdraw)
        for a, target in enumerate(targets):
            err = solve(m, d, a, target, jac)
            if err > 0.0001:
                raise ValueError(
                    f"IK failed for arm {a} at {t}: {err:.5g} {d.qpos[a * 29 : a * 29 + 7]}"
                )
            d.qpos[a * 29 + 7 : a * 29 + 29] = fingers[a]
        # Invert the left-arm Jacobian at the grasp center. Lateral and
        # angular corrections follow the observed plug while it is in the air.
        target = targets[0][0] + targets[0][1] @ rot("z", MOUNT[0]) @ CENTER[0]
        mj.mj_jac(m, d, jac[:3], jac[3:], target, m.body("a0_panda_link8").id)
        j = jac[:, :7]
        gains = (j.T @ np.linalg.inv(j @ j.T + 2.0e-4 * np.eye(6)))[
            :, [0, 1, 5, 3, 4, 2]
        ]
        t -= EXTRA + SWING
        # Disable upright plug alignment during the hand-held inspection.
        t -= min(RETURN, max(0.0, t - 19.32))
        goals.append(
            [
                target[0],
                target[1],
                target[2] - (GLOBE - 2 * LEAD),
                min(1.0, max(0.0, (t - 14.5) / 0.22))
                * min(1.0, max(0.0, (16.45 - t) / 0.10))
                + min(1.0, max(0.0, (t - 19.32) * 6.0))
                * min(1.0, max(0.0, (20.7 - t) * 10.0)),
            ]
        )
        inverse.append(gains)
        grid.append(d.qpos[:N].copy())
    ref = CubicSpline(np.arange(len(grid)) / 50.0, grid)
    # The gentle diagnostic ends with the hand still holding the first
    # insertion, before any change to a pull setpoint or finger opening.
    duration = (EXTRA + SWING + 17.92) if gentle else DURATION
    time = np.arange(round(duration * hz)) / hz
    samples = np.arange(len(grid)) / 50.0
    # Low-force probing before pressing through each shoulder. A negative
    # setpoint limits downward force, a positive one limits the test pull.
    u = time - EXTRA - SWING
    probe = np.zeros(len(u), dtype=np.float32)
    probe[(u >= 16.47) & (u < (17.96 if gentle else 17.16))] = -0.35
    probe[(u >= 17.97) & (u < 18.48)] = 2.65
    u -= RETURN
    probe[(u >= 20.72) & (u < 21.49)] = -0.35
    return (
        np.column_stack((ref(time), ref(time, 1))),
        CubicSpline(samples, inverse)(time),
        CubicSpline(samples, goals)(time),
        probe,
    )
