"""Each material field includes one strip and four separate uneven trimmings."""

import numpy as np

# Each row is x and y (mm), yaw (degrees) and clearance above the block (mm).
PLACEMENT = np.array(
    [
        [
            [-4.034010227013997, -14.758992901509203, 18.60126518716926, 0.0],
            [55.59334608733157, 7.389241638814912, 116.09926607723231, 0.0],
            [62.7281586007509, 25.7742658609648, 76.75950696398836, 24.0],
            [-36.508032235253204, 56.74383987183825, 19.006551958306574, 0.0],
            [75.8187093545316, -5.892567007200213, -149.48662483089387, 24.0],
        ],
        [
            [2.2874876273755396, 32.25179791788211, 186.532796325666, 0.0],
            [86.31610610474286, 2.8322440122519357, -127.45352881453883, 0.0],
            [-39.10026627004839, 7.201399392731616, -17.011552159773927, 0.0],
            [60.269687590159364, 36.00189174318998, 121.8205223737169, 0.0],
            [61.51446815213385, -24.891843147958532, 59.20211113835632, 0.0],
        ],
    ]
)
START = np.column_stack((PLACEMENT[:, 0, :2] * 0.001, np.zeros(2)))


REST = np.array([[0, 0], [-24, 36], [12, 35], [-20, -36], [14, -36]]) * 0.001


def field(p):
    x, y, z = p.T
    u = x / 0.039
    b = y - 0.0043 * np.sin(116 * x + 0.13) + 0.0015 * np.sin(211 * x + 1.1)
    # Rounded edges, a wavy fat seam, uneven trimming and a flat resting base.
    half = (
        0.0154
        + 0.0021 * np.cos(121 * x + 1.2)
        + 0.0012 * np.sin(251 * x + 0.7)
        - 0.0018 * u
        - 0.0037 * u * u
    )
    top = (
        0.0229
        + 0.0036 * np.sin(168 * x + 80 * y)
        - 0.004 * u * u
        + 0.0026 * np.cos(165 * y + 66 * x)
        - 0.002 * (b / 0.017) ** 2
    )
    q = (
        np.c_[abs(x + 0.23 * y) - 0.0397, abs(b) - half, abs(z - 0.5 * top) - 0.5 * top]
        + 0.006
    )
    phi = 0.006 - np.linalg.norm(np.maximum(q, 0.0), axis=1) - np.minimum(q.max(1), 0.0)

    # Separate lobes in the reference lattice. Each carries its own mass,
    # rotation and contact forces, even before the first cut.
    for i, (a, b, h, wob, phase) in enumerate(
        [
            (14.5, 8.2, 17.8, 2.65, 1.2),
            (11.6, 10.6, 17.4, -1.55, 0.6),
            (12.8, 8.8, 18.0, 2.35, 2.1),
            (10.5, 11.9, 18.4, -1.1, 4.5),
        ]
    ):
        X = (x - REST[i + 1, 0]) * 1000
        Y = (y - REST[i + 1, 1]) * 1000
        Z = z * 1000
        u = X / a
        bend = Y - wob * np.sin(u * 2.72 + phase)
        B = b * np.clip(
            1.0
            - 0.25 * u
            + 0.115 * np.sin(4 * u + phase)
            + 0.095 * np.cos(7.2 * u - phase),
            0.46,
            1.38,
        )
        H = h * np.clip(
            1.0
            - 0.21 * u * u
            + 0.115 * np.sin(3.7 * u + phase)
            + 0.12 * np.sin(0.4 * bend + phase)
            - 0.12 * (bend / b) ** 2,
            0.42,
            1.3,
        )
        q = (
            np.c_[
                np.abs(X + 0.2 * bend + 0.08 * (Z - 9)) - a,
                abs(bend) - B,
                abs(Z - 0.5 * H) - 0.5 * H,
            ]
            + 5.4
        )
        lobe = (
            5.4 - np.linalg.norm(np.maximum(q, 0.0), axis=1) - np.minimum(q.max(1), 0.0)
        )
        phi = np.maximum(phi, lobe * 0.001)
    return phi


class Strips:
    def __init__(self, pitch):
        if not 0.0014 <= pitch <= 0.0036:
            raise ValueError("Choose a material pitch of 1.4 to 3.6 mm")
        self.pitch = pitch
        half = np.ceil(np.array([0.044, 0.056]) / pitch).astype(int) + 1
        self.origin = np.r_[-half, -1.5] * pitch
        self.dims = (*(2 * half + 1), int(np.ceil(0.029 / pitch)) + 3)
        coords = np.indices(self.dims).reshape(3, -1).T
        xyz = self.origin + coords * pitch
        self.body = field(xyz).astype(np.float32)
        self.cells = np.flatnonzero(self.body > 0.0).astype(np.int32)
        self.xyz = xyz[self.cells].astype(np.float32)
        self.count = len(self.body)
        self.nodes = len(self.cells)
