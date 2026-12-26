"""Fixtures around the E617 TV work area, in metres relative to the desk."""

import numpy as np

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
        b.box([x, y, 0.0304], [w * 0.69, h * 0.62, 0.0004], PAPER, "")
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
        b.disk([x, y, h * 0.56], r + 0.0002, h * 0.39, PAPER if hue == RED else hue, "")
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
    strip = (0.92, 0.95, 1.0)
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
