"""Two hands pinching the rim tip the draining end of the dish into a fixed tap."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda_pair import HOME
from litchisim.engine.robot.panda_sharpa_pair import solve_wrist

from .model import RY, TAP, TRAY, N

# Sharpa joint targets fitted to the 4 mm wall. Only the fingers and arms
# are commanded. The free dish has no constraints to either hand.
OPEN = np.array(
    [
        1.1572072,
        0.1419155,
        -0.0094596,
        0.1940098,
        0.7991075,
        0.1779764,
        0.2270866,
        1.7112998,
        1.2170308,
        0.1361788,
        0.2034008,
        1.7095242,
        0.591483,
        0.1448626,
        0.141954,
        1.3934704,
        0.4229825,
        0.0793356,
        0.2865959,
        0.1146901,
        0.7784327,
        0.6504057,
    ]
)
GRASP = np.array(
    [
        1.1122016,
        0.1039263,
        0.1112056,
        0.2051035,
        1.0732558,
        0.0751325,
        0.1491257,
        1.7112911,
        0.8346135,
        0.1788561,
        0.0965736,
        1.5861521,
        0.4477215,
        0.2366837,
        0.0455522,
        1.2377676,
        0.3305947,
        0.1564372,
        0.3869226,
        0.0752766,
        0.6420798,
        0.5400669,
    ]
)
CLOSED = np.array(
    [
        1.1171235,
        0.1076509,
        0.0716375,
        0.2333631,
        1.1739898,
        0.0629388,
        0.1812859,
        1.711256,
        0.713075,
        0.1718097,
        0.1364019,
        1.5339551,
        0.3565457,
        0.3227529,
        0.0778029,
        1.1367162,
        0.2677403,
        0.2248939,
        0.4439042,
        0.1403879,
        0.524988,
        0.4691447,
    ]
)
SECONDS = 12.8


def paths(grasp=True, release=False, travel=True):
    frames = []

    def key(t, p, pitch=0.0, yaw=0.0, roll=0.0, hand=CLOSED, clearance=0.0):
        fingers = hand if grasp and (not release or t < 4.0) else OPEN
        frames.append((t, np.r_[p, roll, pitch, yaw, clearance, fingers]))

    key(0.0, TRAY, hand=OPEN, clearance=0.074)
    key(0.13, TRAY, hand=OPEN, clearance=0.074)
    key(0.79, TRAY, hand=OPEN)
    key(1.18, TRAY, hand=GRASP)
    key(1.42, TRAY)
    key(2.04, TRAY + [0, 0, 0.059])

    def wash(t, x, y, pitch, yaw, roll=0.0, z=0.091):
        # Aim in dish coordinates. Wrist pitch backs off as the water load
        # increases. The free dish can tilt and slip against the fingertips.
        r = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True)
        local = [x, y, 0.028] if travel else [0.0, 0.0, 0.028]
        xy = TAP[:2] - r.apply(local)[:2]
        key(t, np.r_[xy, z], pitch, yaw, roll)

    key(2.43, [-0.110, -0.010, 0.092], -0.5, -11.0)
    key(2.85, [-0.067, 0.084, 0.105], 0.1, -27.0)
    wash(3.22, 0.024, -0.015, 1.4, -32, 0.1, 0.118)
    wash(3.58, 0.024, -0.018, 1.6, -27.5, 1.2, 0.122)
    wash(4.15, 0.036, -0.047, 1.8, -5.9, 4.0, 0.130)
    wash(4.52, 0.046, -0.04, 0.8, -6.4, 2.8, 0.124)
    wash(4.83, 0.045, -0.031, 1.8, -6, 4, 0.119)
    # Sweep across the second piece, then reverse with alternating wrist
    # tilts. Only the two hands are commanded throughout the rinse.
    wash(5.25, 0.058, -0.005, 5.8, -12, 5, 0.108)
    wash(5.67, 0.077, 0.018, 6.9, -19, 3.5, 0.102)
    wash(6.09, 0.079, 0.023, 5.7, -16, 4.3, 0.103)
    wash(6.45, 0.057, -0.014, 4.7, -7.8, 4.4, 0.108)
    wash(6.81, 0.03, -0.03, 1.4, -10.3, 0.6, 0.106)
    wash(7.19, 0.065, -0.015, 6.4, -9.8, 6.7, 0.104)
    wash(7.59, 0.034, -0.025, 1.1, -10.2, 3.6, 0.109)
    wash(7.98, 0.068, -0.022, 5.5, -10.8, -3.4, 0.099)
    wash(8.36, 0.037, 0, 2.2, -13, 7, 0.105)
    wash(8.75, 0.071, 0.016, 2.7, -13.8, 1.1, 0.096)
    wash(9.13, 0.041, -0.013000000000000001, 0.1, -12, 5.5, 0.1)
    wash(9.55, 0.073, 0.016, 0.3, -10.3, -1.5, 0.094)
    wash(9.97, 0.053, -0.016, -1.8, -8.2, 2.6, 0.097)
    key(10.51, [-0.090, -0.006, 0.101], -5.5, -6)
    key(11.02, TRAY + [0, 0, 0.056], -7.0)
    key(11.40, TRAY + [0, 0, 0.009], -5.0)
    key(11.52, TRAY)
    key(11.71, TRAY, hand=GRASP)
    key(12.05, TRAY, hand=OPEN)
    key(12.42, TRAY, hand=OPEN, clearance=0.046)
    key(SECONDS, TRAY, hand=OPEN, clearance=0.046)
    return PchipInterpolator(*zip(*frames, strict=True))


def wrist(side, clearance, fingers):
    # Mirror the left hand about the dish centreline for the right arm.
    p = np.array([-0.075556, -0.1250713, 0.1237808])
    mat = Rotation.from_euler(
        "zyx", [-24.6890969, -22.260208, 30.1388241], degrees=True
    ).as_matrix() @ np.diag([-1.0, 1.0, -1.0])
    # Stagger the two pinches to clear the stream as the dish turns.
    p += [(-0.003, -0.042)[side], -RY - 0.002, clearance]
    if side:
        p[1] *= -1
        mat[1] *= -1
        mat[:, 0] *= -1
    return p, mat, fingers


def plan(m, hz, **options):
    d = mj.MjData(m)
    d.qpos[:7] = d.qpos[29:36] = HOME
    # Keep both elbows clear of the dish when approaching the rim.
    d.qpos[0], d.qpos[2] = 0.0, 0.0
    d.qpos[6], d.qpos[35] = -2.10, 1.90
    path = paths(**options)
    times = np.arange(round(SECONDS * 50) + 1) / 50.0
    q = []
    for pose in path(times):
        r = Rotation.from_euler("xyz", pose[3:6], degrees=True).as_matrix()
        for side in range(2):
            p, mat, fingers = wrist(side, pose[6], pose[7:])
            solve_wrist(m, d, side, pose[:3] + r @ p, r @ mat)
            d.qpos[29 * side + 7 : 29 * side + 29] = fingers
        q.append(d.qpos[:N].copy())
    ref = CubicSpline(times, q)
    u = np.arange(round(SECONDS * hz)) / hz
    return np.c_[ref(u), ref(u, 1)]
