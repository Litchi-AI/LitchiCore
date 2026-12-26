"""E222 alternatives for staggered sleeves and a narrower two-hand transfer.

Each row gives time in seconds, x, unsigned y and z in metres, then closure.
The motion planner reflects y for the near hand. Only the wrists and fingers
receive targets. All garment and insert coordinates come from the solver.
"""

import numpy as np

from .motion import sample


def sleeves():
    """Lay the near cuff first and stagger both elbow tucks toward the insert."""

    def side(far):
        t = 3.15 if far else 0.0
        u = 2.98 if far else 0.0
        home = [-0.202, 0.375, 0.115, 0]
        rows = [[0, *home]]
        if far:
            rows.append([t, *home])
        rows.extend(
            [
                [t + 0.74, -0.202, 0.375, 0.01145, 0],
                [t + 1.02, -0.202, 0.375, 0.01145, 1.12],
                [t + 1.81, -0.189, 0.226, 0.147, 1.12],
                [t + 2.66, -0.208, 0.011, 0.027, 1.12],
                [t + 2.93, -0.208, 0.011, 0.027, 0],
                [t + 3.42, -0.193, 0.040, 0.114, 0],
                [u + 4.27, 0.138, 0.212, 0.112, 0],
                [u + 4.82, 0.138, 0.212, 0.0138, 0],
                [u + 5.09, 0.138, 0.212, 0.0138, 1.12],
                [u + 5.74, 0.105, 0.146, 0.107, 1.12],
                [u + 6.30, 0.135, 0.033, 0.026, 1.12],
                [u + 6.59, 0.135, 0.033, 0.026, 0],
            ]
        )
        if far:
            rows.extend(
                [
                    [10.02, 0.135, 0.105, 0.115, 0],
                    [10.97, -0.217, 0.144, 0.110, 0],
                    [11.49, -0.224, 0.135, 0.0106, 0],
                ]
            )
        else:
            rows.extend(
                [
                    [7.05, 0.135, 0.109, 0.116, 0],
                    [8.47, -0.128, 0.172, 0.128, 0],
                    [9.88, -0.217, 0.144, 0.105, 0],
                    [11.49, -0.218, 0.143, 0.0106, 0],
                ]
            )
        return np.array(rows)

    return [side(False), side(True)]


def turn_hem(paths, time):
    """Meet the two corners at the same time, then lay the hem over the yoke."""

    def side(path, x, y):
        return np.array(
            [
                [0, *sample(path, time)],
                [0.64, x, y, 0.0108, 0],
                [0.92, x, y, 0.01055, 1.18],
                [2.16, 0.005, 0.146, 0.216, 1.18],
                [3.39, 0.214, 0.146, 0.051, 1.18],
                [3.63, 0.214, 0.146, 0.051, 0],
                [4.07, 0.221, 0.146, 0.077, 0],
                [4.65, 0.167, 0.139, 0.149, 0],
                [4.85, 0.167, 0.139, 0.149, 0],
            ]
        )

    return [side(paths[0], -0.223, 0.143), side(paths[1], -0.225, 0.153)]


def transfer():
    """Offset the two pickup points and reduce the span while lowering."""

    def side(x, y):
        end = x - 0.481
        return np.array(
            [
                [0, 0.167, 0.139, 0.149, 0],
                [0.8, x, y, 0.0097, 0],
                [1.09, x, y, 0.00942, 1.22],
                [2.07, x, 0.148, 0.305, 1.22],
                [2.70, x - 0.048, 0.148, 0.305, 1.22],
                [4.66, end - 0.091, 0.148, 0.305, 1.22],
                [5.23, end - 0.091, 0.148, 0.15555, 1.22],
                [6.08, end, 0.135, 0.026, 1.22],
                [6.44, end, 0.135, 0.026, 0],
                [7.16, end, 0.155, 0.133, 0],
                [8.10, -0.317, 0.260, 0.175, 0],
                [8.50, -0.317, 0.260, 0.175, 0],
            ]
        )

    return [side(0.148, 0.154), side(0.144, 0.156)]


def smooth():
    """Regrasp at different depths and draw the two corners to a common x."""

    def side(x, y, z, down):
        return np.array(
            [
                [0, -0.317, 0.260, 0.175, 0],
                [0.74, x, y, 0.133, 0],
                [1.29, x, y, z, 0],
                [1.58, x, y, z - 0.002, 1.15],
                [2.16, x + 0.044, y, 0.117, 1.15],
                [3.20, -0.248, 0.147, down, 1.15],
                [3.54, -0.248, 0.147, down, 0],
                [4.15, -0.214, 0.147, 0.118, 0],
                [5.32, -0.321, 0.292, 0.177, 0],
                [6.80, -0.321, 0.292, 0.177, 0],
            ]
        )

    return [side(-0.424, 0.112, 0.052, 0.034), side(-0.447, 0.09, 0.049, 0.031)]


def transfer_and_smooth(start):
    """Follow the withdrawal with the hem stroke on the same servo timeline."""
    paths = []
    for carry, draw in zip(transfer(), smooth(), strict=True):
        # The final carry key holds the open hands still. End this dwell at
        # the stroke's first key without resetting the simulated state.
        if not (carry[-2, 0] < start <= carry[-1, 0]) or not np.allclose(
            carry[-2:, 1:], draw[0, 1:]
        ):
            raise ValueError("Expected an open-hand dwell before smoothing")
        draw[:, 0] += start
        paths.append(np.vstack((carry[:-1], draw)))
    return paths
