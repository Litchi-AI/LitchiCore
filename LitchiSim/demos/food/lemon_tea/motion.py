"""The reference commands two palms. Objects are initialized once at their stations."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..meat_transfer.model import ry
from ..meat_transfer.motion import GUIDE

GRIP = np.array([0.039, 0.175, 0.08])
HANDLE_TWIST = 47.0
TWIST = ry(HANDLE_TWIST)
HZ, FPS = 500, 25
FILM_FPS = 30
DT = 1.0 / HZ
END = 41.6
# The operator looks down the -X axis. +Y is the tool rack side.
TABLE = -0.044
BOARD = (-0.036, 0.0, 0.215, 0.176)
GLASS = np.array([0.252, 0.0, TABLE + 0.006])
PRESS = np.array([0.0, 0.0, 0.006])
FILL = np.array([-0.182, 0.0, 0.006])
SPOUT = (-0.182, 0.0, 0.247)
PAPER = (-0.278, -0.246, TABLE + 0.005)
PAPER_RADIUS = 0.042
PAPER_BASE = 0.032
PAPER_HEIGHT = 0.110
HANDLE = np.array([0.05039, -0.13206, 0.067])
CUTTER = np.array([0.055, 0.29, 0.012])
ROD = np.array([-0.366, 0.32, 0.013])
NECK = np.array([0.0, 0.0, 0.215])
HEIGHT = 0.130
RADIUS = 0.050
HEAD = 0.020
PUSH = np.array([-0.182, 0.0, 0.390])
CUP_ROT = Rotation.from_euler("XZ", [90.0, 90.0], degrees=True).as_matrix()
PESTLE = Rotation.from_euler("ZX", [120, 90.0], degrees=True).as_matrix()


def choreograph(
    *,
    depth=0.0001,
    lift=0.00034,
    dump=-28.0,
    yaw=0.0,
    shift=0.0,
    push=0.002,
    feed=True,
    pour=-107.0,
    tilt=0.0,
):
    knife = []
    left = []

    def add(t, edge, angle=0.0, close=1.0, twist=0.0):
        r = Rotation.from_euler("ZY", [twist, angle], degrees=True).as_matrix()
        knife.append((t, edge + r @ GRIP, r @ TWIST, close))

    def rod(t, tip, grip=1.0, spin=0.0):
        r = Rotation.from_euler("z", spin, degrees=True).as_matrix()
        knife.append((t, tip + r @ NECK, r @ PESTLE, grip))

    def cup(t, base, grip=1.0, angle=0.0):
        r = ry(angle)
        left.append((t, base + r @ HANDLE, r @ CUP_ROT, grip + 1.0))

    add(0, CUTTER + [0, 0, 0.12], close=0.0)
    add(0.68, CUTTER, close=0.0)
    add(0.96, CUTTER)
    add(1.54, CUTTER + [0, 0, 0.12])
    add(2.44, [-0.016, -0.016, 0.09], tilt, twist=yaw)
    for i, x in enumerate([-0.016, 0.0, 0.016]):
        t = 2.86 + i * 1.19
        for delay, y, z in [
            (0, -0.016, 0.059),
            (0.49, 0.012, depth),
            (0.59, 0.014, depth),
            (0.89, 0.005, 0.054),
        ]:
            add(
                t + delay,
                [x + shift + np.tan(np.radians(tilt)) * z, y, z],
                tilt,
                twist=yaw,
            )
    add(6.39, [0.01, 0, 0.093], tilt, twist=yaw)
    add(6.88, [-0.070, 0.0, 0.095])
    add(8.62, [-0.071, 0.0, 0.052], -87.0)
    add(9.17, [-0.071, 0.0, lift], -87.0)
    add(10.21, [0.063, 0.0, lift], -87.0)
    add(11.06, [0.063, 0.0, 0.160], -93.2)
    add(12.20, [0.226, 0.0, 0.155], -90.0)
    add(12.64, [0.226, 0.0, 0.123], -90.0)
    add(13.58, [0.224, 0.0, 0.110], dump)
    add(13.94, [0.224, 0.0, 0.110], dump)
    add(14.65, [0.123, 0.025, 0.176], -18.0)
    add(15.56, CUTTER + [0, 0, 0.114])
    add(16.15, CUTTER)
    add(16.47, CUTTER, close=0.0)
    add(17.05, CUTTER + [0, 0, 0.13], close=0.0)
    rod(18.32, ROD + [0.0, 0, 0.118], 0.0)
    rod(18.96, ROD, 0.0)
    rod(19.28, ROD)
    rod(20.03, ROD + [0.0, 0, 0.184])
    rod(21.26, PRESS + [0.0, 0, 0.176])
    rod(21.84, PRESS + [0.0, 0, 0.073])
    for i, (x, y) in enumerate([(-0.006, -0.001), (0.009, -0.007), (0.0, 0.009)]):
        t = 22.23 + i * 0.88
        rod(t, PRESS + [x, y, push], spin=-7.0)
        rod(t + 0.13, PRESS + [x, y, push], spin=6.0)
        rod(t + 0.48, PRESS + [x * 0.2, y * 0.2, 0.074], spin=2.0)
    rod(25.22, PRESS + [0.0, 0, 0.182])
    rod(26.52, ROD + [0.0, 0, 0.178])
    rod(27.24, ROD)
    rod(27.61, ROD, 0.0)
    rod(28.21, ROD + [0, 0.0, 0.154], 0.0)
    add(29.80, [0.079, 0.146, 0.170], close=0.0)
    add(END, [0.079, 0.146, 0.170], close=0.0)

    for t, x, y, z in [
        (0, 0.125, -0.179, 0.272),
        (2.5, 0.133, -0.042, 0.265),
        (3.1, 0.085, -0.015, 0.207),
        (6.35, 0.083, -0.015, 0.208),
        (6.89, 0.115, -0.015, 0.266),
        (9.07, 0.093, -0.015, 0.207),
        (10.08, 0.070, -0.015, 0.2055),
        (10.40, 0.070, -0.015, 0.229),
        (10.74, 0.102, -0.061, 0.384),
        (11.11, 0.122, -0.16, 0.368),
        (11.66, 0.121, -0.174, 0.269),
        (13.95, 0.105, -0.185, 0.245),
    ]:
        left.append((t, np.array([x, y, z]), GUIDE, 0.0))
    cup(15.38, GLASS + [0, -0.134, 0.128], 0.0)
    cup(16.25, GLASS + [0, -0.11, 0], 0.0)
    cup(17.05, GLASS, 0.0)
    cup(17.43, GLASS, 1.0)
    cup(18.13, GLASS + [0, 0, 0.116])
    cup(19.36, PRESS + [0, 0, 0.059])
    cup(19.99, PRESS)
    cup(25.25, PRESS)
    cup(25.86, PRESS + [0, 0, 0.036])
    cup(26.81, FILL + [0, 0, 0.035])
    cup(27.38, FILL)
    cup(27.70, FILL, 0.0)
    cup(28.37, FILL + [0, -0.112, 0.037], 0.0)
    cup(28.96, FILL + [0.042, -0.133, 0.158], 0.0)
    # An extended finger opens the spring return valve. Its stroke controls the jet.
    for t, off in [(29.65, -0.026), (30.02, 0.032), (31.84, 0.032), (32.21, -0.029)]:
        reach = off if feed else -0.038
        left.append((t, PUSH + [0.047 - reach, -0.193, 0.0], CUP_ROT, 0.0))
    cup(32.97, FILL + [0.01, -0.124, 0.014], 0.0)
    cup(33.65, FILL, 0.0)
    cup(33.95, FILL)
    cup(34.45, FILL + [0, 0, 0.041])
    cup(35.32, [-0.059, -0.182, 0.132])

    def tip(t, angle):
        # Roll the wrist around the near lip.
        rim = np.array([PAPER[0] + 0.027, PAPER[1], 0.115])
        r = ry(angle)
        cup(t, rim - r @ np.array([-0.049, 0, 0.130]), angle=angle)

    tip(35.97, -32.0)
    tip(36.91, pour)
    tip(37.33, pour)
    cup(38.23, [-0.056, -0.177, 0.11])
    cup(39.57, GLASS + [0, 0, 0.105])
    cup(40.19, GLASS)
    cup(40.5, GLASS, 0.0)
    cup(41.3, GLASS + [0, -0.151, 0.068], 0.0)
    return knife, left


def interpolate(poses, times):
    stamps = np.array([r[0] for r in poses])
    i = np.searchsorted(stamps, times).clip(1, len(stamps) - 1)
    u = ((times - stamps[i - 1]) / (stamps[i] - stamps[i - 1])).clip(0, 1)
    u = u * u * (3.0 - 2.0 * u)

    def between(x):
        x = np.array(x)
        return x[i - 1] + (x[i] - x[i - 1]) * u[:, None]

    rots = Rotation.from_matrix([p[2] for p in poses])
    a = rots[i - 1]
    r = a * Rotation.from_rotvec((a.inv() * rots[i]).as_rotvec() * u[:, None])
    return (
        between([p[1] for p in poses]),
        r.as_matrix(),
        between([[p[3]] for p in poses])[:, 0],
    )
