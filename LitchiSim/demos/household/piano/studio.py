"""Static practice-room dressing, in millimetres relative to the bench."""

import numpy as np

from demos.household.bead_sweeping.tools import rounded
from demos.household.watercolor.appearance import linear


def room(sc):
    """Keep the shelf, scores and absorption panels outside the work volume."""

    def block(center, size, color, radius=2):
        rounded(sc, center, size, radius, linear(color), "joinery")

    # Pale lime plaster, oak skirting and the room return.
    for sign in (-1, 1):
        block([sign * 1762, -297.5, -741], [16, 2675, 118], "82644b")
    block([1800, 0, 630], [60, 3700, 2860], "b9b4a7")
    # Real opening in the west wall. Glazing bars cast the window shadows.
    for y, width in [(-1530, 640), (1250, 1200)]:
        block([-1800, y, 630], [60, width, 2860], "b9b4a7")
    for z, height in [(-280, 1040), (1910, 300)]:
        block([-1800, -280, z], [60, 1860, height], "b9b4a7")
    for y in (-1180, -555, 80, 620):
        block([-1800, y, 1000], [74, 60, 1520], "ece5d7")
    for z in (260, 1030, 1740):
        for y, width in [(-867.5, 565), (-237.5, 575), (350, 480)]:
            block([-1800, y, z], [68, width, 40], "ece5d7")
    block([0, 1070, 630], [3540, 60, 2860], "b6b2a5")
    block([0, 1032, -741], [3508, 16, 118], "82644b")
    block([0, -1660, 630], [3540, 50, 2860], "968e83")
    # The east wall has oak slats spaced to expose the felt backing.
    block([1746, 140, 395], [48, 1280, 1480], "383936")
    for j in range(20):
        block([1712, -464 + j * 64, 395], [20, 38, 1480], "937257")
    # Low wall-mounted library. Loose folios have cloth spines and gilt bands.
    block([0, 917, -13], [2260, 246, 30], "88654c")
    block([0, 917, 386], [2260, 246, 30], "88654c")
    for x in (-1116, -359, 359, 1116):
        block([x, 917, 186.5], [28, 246, 369], "7b5944")
    rng = np.random.default_rng(503)
    for x0, count in [(-1070, 19), (-275, 12), (435, 15)]:
        x = x0
        for _ in range(count):
            w, h = rng.integers(11, 34), rng.integers(225, 342)
            y = rng.integers(810, 837)
            c = rng.choice(["36464b", "405958", "6b4139", "ba986e", "75644e", "ded6b9"])
            block([x + w / 2, y + 97, 2 + h / 2], [w, 194, h], c)
            for z in (28, h - 29):
                block([x + w / 2, y - 0.25, z], [w - 4, 0.5, 1.7], "bc9c63", 0.12)
            x += w + rng.integers(1, 4)

    _metronome(sc, block)
    for j, color in enumerate(("51423a", "7d3430", "285451", "47464b")):
        x, y = 175 + 7 * (j % 3), 917 + 4 * (j % 2)
        z = 2 + 27 * j
        for dz in (1, 26):
            block([x, y, z + dz], [291, 214, 2], color, 1)
        block([x, y + 3, z + 13.5], [284, 204, 23], "d4c7ac")
        block([x, y - 105, z + 13.5], [291, 4, 23], color, 1)


def _metronome(sc, block):
    """A parked mechanical metronome in the gap between the folios."""
    x, y = -472, 900
    block([x, y, 11], [117, 138, 18], "322624", 5)
    block([x, y, 22], [114, 136, 4], "bb9458")
    points = [
        (x + a * w, y + b * d, z)
        for z, w, d in [(24, 55, 65), (229, 18, 24)]
        for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([(i, j, j + 4), (i, j + 4, i + 4)])
    sc.mesh(np.asarray(points) * 0.001, faces, linear("763d29"), "casework")
    block([x, y, 231], [36, 48, 4], "392925")

    # The sloping front rises 5 mm for every 1 mm of depth.
    def line(x1, x2, z1, z2, radius, depth, color):
        pts = [(x + u, 835 + 0.2 * (z - 24) - depth, z)
               for u, z in ((x1, z1), (x2, z2))]
        sc.wire(np.array(pts) * 0.001, radius * 0.001, linear(color))

    for i in range(34):
        z = 70 + 4.4 * i
        w = 14 if i % 5 == 0 else 9
        line(-w, w, z, z, 0.6, 0.7, "e5c684")
    line(0, 0, 42, 218, 2, 3.6, "25282b")
    line(-11, 11, 135, 135, 4, 9.72, "d5b376")
    sc.disk([x / 1000, 0.828, 0.047], 0.011, 0.012, linear("bf8a47"), "metal", "y")
