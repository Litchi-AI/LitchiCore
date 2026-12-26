"""Offline Panda reference and fitted three-finger pinch for the stamp."""

import numpy as np

from litchisim.engine.robot.panda_precision import interpolate, reference

from .model import DT, ORIENT, PAD, PAGE, REST

FPS = 25
N = 20
SECONDS = 11.6
OFFSET = np.array([-0.014, 0.019, 0.075])

# Fitted distal pad centres on opposing long faces of the 48 x 28 mm block.
OPEN = np.array(
    [
        0.71322,
        -1.483,
        0.92058,
        1.569,
        0.71264,
        -0.08451,
        0.96478,
        0.76348,
        0.84225,
        0.03128,
        0.83711,
        0.75638,
        0.85,
        0.10,
        0.86,
        0.75,
        0.86,
        0.17,
        0.86,
        0.76,
    ]
)
CLOSED = np.array(
    [
        0.664,
        -1.306,
        1.108,
        1.136,
        0.820,
        -0.125,
        1.042,
        0.792,
        0.952,
        0.035,
        0.902,
        0.777,
        0.85,
        0.10,
        0.86,
        0.75,
        0.86,
        0.17,
        0.86,
        0.76,
    ]
)


def path(depth, skip, shift):
    sheet = PAGE + [shift, 0.0, 0.0]
    above = np.array([0.0, 0.0, 0.082])
    approach = np.array([0.0, 0.0, 0.022])
    stroke = np.array([0.0, 0.0, depth])
    motion = [
        (0.0, REST + [0.134, -0.143, 0.074]),
        (0.492, REST + [0.0, 0.0, 0.066]),
        (0.75, REST),
        (1.38, REST),
        (2.0, REST + above),
        (2.86, PAD + above),
        (3.32, PAD + approach),
        (3.65, PAD + (approach if skip else -stroke)),
        (3.98, PAD + (approach if skip else -stroke)),
        (4.68, PAD + above),
        (6.06, sheet + above),
        (6.6, sheet + approach),
        (6.94, sheet - stroke),
        (7.25, sheet - stroke),
        (7.85, sheet + above),
        (8.57, REST + above),
        (9.08, REST),
        (9.52, REST),
        (9.87, REST + [0.0, 0.0, 0.066]),
        (10.40, REST + [0.113, -0.158, 0.072]),
    ]
    return [
        (t + (0.80 if t >= 3.98 else 0.0) + (0.4 if t >= 7.25 else 0.0), p)
        for t, p in motion
    ]


def plan(m, seconds=SECONDS, depth=0.003, skip=False, shift=0.0, drop=False):
    arm = reference(m, path(depth, skip, shift), ORIENT, OFFSET, seconds, FPS, DT)
    t = np.arange(round(seconds / DT)) * DT
    k = 2.1 if drop else 10.34
    grip = [
        interpolate(
            u, [(0.0, 0.0), (0.81, 0.0), (1.22, 1.0), (k, 1.0), (k + 0.29, 0.0)]
        )
        for u in t
    ]
    return np.column_stack((arm, grip))
