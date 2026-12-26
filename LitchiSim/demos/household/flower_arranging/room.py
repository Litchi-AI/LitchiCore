"""Set dressing beyond the reach of the arms. All coordinates here are metres."""

import numpy as np

from demos.household.bead_sweeping.tools import panels
from demos.household.watercolor.appearance import linear

from .scene import g


def room(sc):
    def soft(pos, size, shade, power=0.32, rotation=0.0, lean=0.0):
        lat = np.linspace(-1.5707, 1.5707, 26)[:, None]
        angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        shape = np.stack(
            np.broadcast_arrays(
                np.cos(lat) * np.cos(angle), np.cos(lat) * np.sin(angle), np.sin(lat)
            ),
            axis=-1,
        )
        pts = np.sign(shape) * np.abs(shape) ** power * np.array(size) * 0.5
        points = pts.reshape(-1, 3) @ (g.rot("y", rotation) @ g.rot("x", lean)).T
        sc.mesh(
            points + pos,
            panels(26, 64, caps=True),
            linear(shade),
            "rubber",
            smooth=True,
        )

    sc.box([0, 1.925, 0.31], [10, 0.06, 3.3], linear("e5e1d7"), "rubber")
    sc.box([0, 1.88, -0.73], [10, 0.06, 0.15], linear("eee6da"), "rubber")
    # Low sofa and soft cushions from the room surrounding the work surface.
    soft([0, 1.38, -0.578], [2.51, 0.85, 0.275], "697975", 0.15)
    soft([0, 1.713, -0.26], [2.44, 0.25, 0.87], "8b9996", 0.18)
    for side in [-1, 1]:
        soft([side * 1.155, 1.39, -0.32], [0.22, 0.91, 0.55], "98a9a4", 0.22)
    for x in [-0.694, 0, 0.694]:
        soft([x, 1.35, -0.40], [0.707, 0.78, 0.166], "b4bfb4", 0.27)
        soft([x, 1.595, -0.078], [0.704, 0.27, 0.65], "abbcb7", 0.36, 0, -0.105)
    for x, angle, tint in [
        (-0.82, 0.21, "d6c1a7"),
        (-0.48, -0.29, "e5dfcd"),
        (0.806, -0.14, "597571"),
    ]:
        soft([x, 1.334, -0.108], [0.439, 0.194, 0.413], tint, 0.49, angle, -0.22)
    for i, x in enumerate([-0.68, 0, 0.68]):
        sc.box([x, 1.86, 0.91], [0.507, 0.044, 0.68], linear("755942"), "rubber")
        sc.box([x, 1.83, 0.91], [0.48, 0.024, 0.652], linear("faf4e9"), "rubber")
        for j, color in enumerate(["a5b6a6", "be9e6d", "53736a"]):
            soft(
                [
                    x + 0.07 * np.cos(2.08 * (j + i)),
                    1.812 - j * 0.002,
                    0.81 + 0.096 * j,
                ],
                [0.141, 0.003, 0.214],
                color,
                0.95,
                (-1) ** i * (j - 0.7) * 0.54,
            )
