"""Fixtures around the E617 TV work area, in metres relative to the desk."""

import numpy as np
from scipy.interpolate import CubicSpline

from litchisim.render.ovrtx.workshop import BLACK, DARK, STEEL, WHITE

KRAFT = (0.42, 0.265, 0.125)
PAPER = (0.77, 0.756, 0.665)
RUBBER = (0.013, 0.017, 0.023)
BLUE = (0.017, 0.08, 0.386)
RED = (0.41, 0.035, 0.024)
BRASS = (0.37, 0.208, 0.06)


def kit(b):
    """The tool view faces +X. The driver and its two load-bearing rails come from MJCF."""
    rng = np.random.default_rng(2617)
    # Tools, parcel and parts bins stop short of the range swept by the right wrist.
    for x, y, w, h in [(0.52, -0.13, 0.174, 0.088), (0.553, -0.42, 0.193, 0.095)]:
        b.box([x, y, 0.003], [w, h, 0.006], KRAFT, "")
        for sign in (-1, 1):
            b.box([x + sign * w / 2, y, 0.018], [0.003, h, 0.036], KRAFT, "")
            b.box([x, y + sign * h / 2, 0.018], [w, 0.003, 0.036], KRAFT, "")
        for i in range(6):
            color = [BLUE, RUBBER, STEEL, BRASS, DARK, RED][i]
            a = x + rng.uniform(-0.019, 0.024)
            c = y + 0.013 * (i - 2.5)
            b.disk([a, c, 0.012], 0.003, 0.12, STEEL, axis="x", n=12)
            b.disk([a - 0.027, c, 0.012], 0.006, 0.067, color, "rubber", axis="x")
            b.disk([a - 0.058, c, 0.012], 0.0062, 0.004, BRASS, axis="x")
        for i in range(9):
            p = [x + rng.uniform(-0.045, 0.073), y + rng.uniform(-0.033, 0.033), 0.02]
            b.disk(p, 0.005, 0.003, STEEL, n=6)
    for x, y, w, h in [(0.536, -0.003, 0.156, 0.088), (0.713, 0.032, 0.081, 0.047)]:
        b.box([x, y, 0.015], [w, h, 0.03], KRAFT, "")
        b.box([x, y, 0.0301], [w, 0.029, 0.0002], (0.52, 0.36, 0.21), "")
        b.box([x, y, 0.0304], [w * 0.69, h * 0.62, 0.0004], PAPER, "batch" if w > 0.1 else "")
        for j in range(13):
            b.box(
                [x + w * 0.16, y + (j - 6) * 0.027 * h, 0.0307],
                [w * 0.16, h * rng.uniform(0.006, 0.02), 0.0002],
                DARK,
                "",
            )
    # Coiled test leads beside the bits.
    for i in range(3):
        t = np.linspace(0, 6 * np.pi, 86)
        b.wire(
            np.c_[
                0.453 + 0.049 * np.cos(t),
                -0.201 + 0.021 * np.sin(t),
                0.004 + 0.013 * i + t * 0.00062,
            ],
            0.002,
            (BLACK, RED, DARK)[i],
        )
    # Stainless kettle with a tapered body, rolled seams and curved handle.
    for z, r, h, c in [
        (0.009, 0.08, 0.018, RUBBER),
        (0.034, 0.073, 0.032, STEEL),
        (0.089, 0.069, 0.079, STEEL),
        (0.135, 0.061, 0.014, STEEL),
        (0.149, 0.056, 0.014, DARK),
        (0.158, 0.04, 0.005, STEEL),
    ]:
        b.disk([0.788, -0.193, z], r, h, c)
    a = np.linspace(0, np.pi, 34)
    b.wire(
        np.c_[
            0.785 + 0.062 * np.cos(a),
            -0.249 - 0.061 * np.sin(a),
            0.086 + 0.039 * np.cos(a),
        ],
        0.012,
        RUBBER,
    )
    for x, y, r, h, hue in [
        (0.697, -0.319, 0.025, 0.105, BLUE),
        (0.671, -0.387, 0.025, 0.096, BLUE),
        (0.784, -0.376, 0.023, 0.118, RED),
        (0.552, 0.226, 0.031, 0.133, BRASS),
    ]:
        b.disk([x, y, h / 2], r, h, hue, "")
        b.disk([x, y, h * 0.56], r + 0.0002, h * 0.39,
               PAPER if hue == RED else hue, "bottle" if hue == BRASS else "")
        b.disk(
            [x, y, h + 0.011],
            r * 0.63,
            0.022,
            (0.65, 0.52, 0.024) if hue == BLUE else STEEL,
        )
    for x, y in [(0.649, -0.214), (0.566, -0.25)]:
        b.disk([x, y, 0.019], 0.034, 0.038, STEEL)
        b.disk([x, y, 0.0382], 0.031, 0.0004, DARK, "rubber")
    b.box([0.711, -0.069, 0.009], [0.14, 0.064, 0.018], WHITE, "")
    for i in range(2):
        for j in range(4):
            b.box(
                [0.662 + j * 0.033, -0.085 + i * 0.032, 0.0182],
                [0.028, 0.024, 0.0004],
                BLUE if j < 3 else DARK,
                "",
            )
    for z in range(19):
        x, y = rng.uniform(-0.012, 0.012, 2)
        b.box(
            [0.673 + x, -0.554 + y, 0.002 + 0.004 * z],
            [0.39, 0.14, 0.0037],
            (KRAFT, PAPER, WHITE, DARK)[z % 4],
            "",
        )
    b.box([0.686, -0.54, 0.086], [0.161, 0.081, 0.022], DARK, "rubber")
    for j in range(5):
        b.disk(
            [0.691, -0.53 + 0.008 * j, 0.098],
            [0.001, 0.002][j % 2],
            0.129,
            STEEL,
            axis="x",
        )


def shop(b):
    """Shelves and a lit side bench are also visible in the mirror."""
    rng = np.random.default_rng(61217)
    b.box([0, -1.37, 0.33], [3.3, 0.034, 2.61], (0.225, 0.237, 0.243), "rubber")
    y = -1.12
    for z in (-0.07, 0.228, 0.524, 0.82):
        b.box([0, y, z], [2.94, 0.355, 0.018], DARK)
        x = -1.423
        while x < 1.3:
            w, h = rng.uniform(0.075, 0.194, 2)
            hue = (KRAFT, DARK, RUBBER, BRASS, PAPER)[rng.integers(5)]
            depth = rng.uniform(0.17, 0.307)
            b.box([x + w / 2, y, z + 0.009 + h / 2], [w, depth, h], hue, "rubber")
            if rng.random() < 0.66:
                b.box(
                    [x + 0.43 * w, y + depth / 2 + 0.0003, z + 0.41 * h],
                    [w * 0.62, 0.0006, 0.024],
                    PAPER,
                    "",
                )
            if h < 0.132:
                b.box(
                    [x + w / 2, y, z + 0.038 + h],
                    [w * 1.03, depth * 1.017, 0.058],
                    DARK,
                    "rubber",
                )
            x += w + rng.uniform(0.003, 0.055)
    # Raised side bench, stored boards, instrument cases and test leads.
    b.box([-0.758, 0.659, 0.089], [0.41, 0.228, 0.178], (0.124, 0.112, 0.093), "rubber")
    for i in range(6):
        b.box(
            [-0.74, 0.661, 0.188 + 0.021 * i],
            [0.37 - 0.01 * i, 0.218, 0.019],
            (PAPER, KRAFT, DARK)[i % 3],
            "",
        )
    for x in (-0.954, -0.558):
        b.box([x, 0.662, 0.326], [0.014, 0.241, 0.65], DARK)
    b.box([-0.766, 0.661, 0.59], [0.41, 0.239, 0.019], PAPER, "")
    for i in range(5):
        b.box(
            [-0.91 + 0.076 * i, 0.67, 0.652],
            [0.07, 0.155, 0.102],
            (KRAFT, PAPER, DARK)[i % 3],
            "",
        )
    strip = (0.54, 0.57, 0.60)
    b.box([-0.764, 0.551, 0.568], [0.406, 0.034, 0.016], strip, "lamp")
    for x in (-0.973, 0.97):
        b.box([x, -0.093, 0.216], [0.024, 1.75, 0.84], (0.52, 0.54, 0.53), "rubber")
    # Binders and spools behind the parts bench.
    for i in range(12):
        y = -0.67 + 0.052 * i
        height = rng.uniform(0.081, 0.21)
        b.box(
            [0.907, y, height / 2],
            [0.052, 0.049, height],
            (PAPER, KRAFT, DARK)[i % 3],
            "",
        )
        b.box([0.88, y, height * 0.7], [0.001, 0.041, 0.028], WHITE, "")
    for axis in (0, 1):
        for i in range(-4, 5):
            p, size = [0, 0, -0.752], [3, 3, 0.001]
            p[axis], size[axis] = i * 0.326, 0.002
            b.box(p, size, (0.26, 0.251, 0.24), "")


def instruments(b):
    """An idle multimeter on the left return. Both probes remain in their clips."""
    b.parent = "/World"
    boot = (0.666, 0.279, 0.024)
    phenolic = (0.037, 0.043, 0.048)
    x, y = -0.639, -0.326
    b.box([x, y, 0.018], [0.084, 0.157, 0.036], boot, "rubber")
    b.box([x, y, 0.033], [0.076, 0.151, 0.012], phenolic, "rubber")
    for side in (-1, 1):
        for end in (-1, 1):
            b.disk([x + side * 0.037, y + end * 0.071, 0.019], 0.009, 0.038, boot, "rubber")
    b.box([x, y + 0.043, 0.04], [0.066, 0.039, 0.003], RUBBER, "rubber")
    b.box([x, y + 0.043, 0.0416], [0.059, 0.029, 0.0004], (0.154, 0.19, 0.162), "screen")
    for j in range(4):
        b.box([x - 0.0255 + j * 0.017, y + 0.015, 0.04],
              [0.012, 0.005, 0.003], boot if j == 0 else DARK, "rubber")
    for a in np.linspace(-2.34, 2.34, 17):
        v = np.array([np.sin(a), np.cos(a)])
        b.disk([x + v[0] * 0.024, y - 0.018 + v[1] * 0.024, 0.0392],
               0.0009, 0.0003, PAPER, "")
    b.disk([x, y - 0.018, 0.043], 0.019, 0.009, RUBBER, "rubber")
    b.box([x, y - 0.018, 0.05], [0.009, 0.034, 0.006], phenolic, "")
    b.box([x, y - 0.006, 0.0531], [0.002, 0.007, 0.0004], PAPER, "")
    for j, hue in enumerate((RED, RUBBER, RED)):
        u = x - 0.024 + 0.024 * j
        b.disk([u, y - 0.06, 0.04], 0.006, 0.003, hue, "")
        b.disk([u, y - 0.06, 0.0417], 0.0038, 0.0006, BRASS)
        b.disk([u, y - 0.06, 0.0421], 0.0024, 0.0003, RUBBER, "")
        if j == 0:
            continue
        b.disk([u, y - 0.06, 0.05], 0.0049, 0.018, hue, "rubber")
        px = -0.57 + j * 0.029
        b.box([px, -0.34, 0.003], [0.018, 0.05, 0.006], DARK)
        b.disk([px, -0.34, 0.012], 0.006, 0.108, hue, "rubber", axis="y")
        b.disk([px, -0.298, 0.012], 0.0104, 0.003, hue, "", axis="y")
        b.disk([px, -0.274, 0.012], 0.0035, 0.033, hue, "", axis="y")
        b.disk([px, -0.245, 0.012], 0.0014, 0.025, STEEL, axis="y")
        for t in range(6):
            b.disk([px, -0.372 + t * 0.004, 0.012], 0.0064, 0.0014, RUBBER, "rubber", axis="y")
        path = [
            [u, y - 0.06, 0.057], [u, -0.40, 0.059], [u - 0.005, -0.439, 0.016],
            [u + 0.009, -0.482, 0.003], [-0.568, -0.489 - j * 0.03, 0.002],
            [px, -0.473, 0.003], [px, -0.421, 0.011], [px, -0.392, 0.012],
        ]
        cord = CubicSpline(np.arange(len(path)), path)(np.linspace(0, len(path) - 1, 76))
        cord[:, 2] = np.maximum(cord[:, 2], 0.0019)
        b.wire(cord, 0.00185, hue)


def rail(b):
    """Enamel strips on the side partitions and the shelf over the lead hooks."""
    enamel = (0.29, 0.334, 0.345)
    for side in (-1, 1):
        x = side * 0.956
        b.box([x, -0.435, 0.135], [0.009, 0.774, 0.087], enamel, "")
        for z in (0.095, 0.175):
            b.box([x - side * 0.005, -0.435, z], [0.002, 0.774, 0.003], DARK)
        for j in range(6):
            y = -0.748 + j * 0.124
            b.box([x - side * 0.005, y, 0.402], [0.001, 0.002, 0.444], enamel, "")
            b.disk([x - side * 0.006, y, 0.159], 0.003, 0.002, STEEL, axis="x", n=6)
        for y in (-0.453, -0.371, -0.289):
            b.box([x - side * 0.007, y, 0.135], [0.007, 0.065, 0.062], PAPER, "")
            b.disk([x - side * 0.011, y, 0.135], 0.021, 0.002, DARK, axis="x")
            b.disk([x - side * 0.012, y, 0.135], 0.019, 0.002, PAPER, "", axis="x")
            for offset in (-0.0095, 0.0095):
                b.disk([x - side * 0.014, y + offset, 0.135], 0.0029, 0.002, RUBBER, "", axis="x")
    b.box([0.727, 0.64, 0.454], [0.362, 0.022, 0.046], enamel, "")
    b.box([0.727, 0.663, 0.526], [0.362, 0.204, 0.012], DARK)
    for j, hue in enumerate((DARK, DARK, KRAFT, DARK, KRAFT, DARK)):
        p = [0.582 + 0.057 * j, 0.661, 0.57]
        b.box(p, [0.053, 0.183, 0.076], hue, "")
        b.box([p[0], 0.569, 0.58], [0.041, 0.002, 0.018], PAPER, "")
        b.box([p[0], 0.563, 0.554], [0.028, 0.014, 0.004], STEEL)
