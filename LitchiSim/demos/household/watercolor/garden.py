"""A small botanical study. These are hand waypoints, not pigment masks."""

import numpy as np

from .scene import START, TOWEL, TRAY, WELLS


class Study:
    def __init__(self, control):
        self.control = control
        self.rows = [[0, *START], [0.25, *START]]
        self.dips = 0

    def add(self, dt, x, y, z):
        self.rows.append([round(self.rows[-1][0] + dt, 4), x, y, z])

    def approach(self, x, y, z):
        _, a, b, c = self.rows[-1]
        distance = np.hypot(x - a, y - b)
        if distance > 48:
            h = max(26.0, c, z, min(46.0, distance * 0.25))
            dt = np.ceil((0.33 + distance * 0.0028) * 20) / 20
            self.add(dt / 2, 0.5 * (a + x), 0.5 * (b + y), h)
            self.add(dt / 2, x, y, z)
        else:
            self.add(round(0.095 + distance * 0.005, 2), x, y, z)

    def dip(self, well):
        x, y, z = TRAY + WELLS[well]
        x -= 2.5
        y -= 0.25
        skip = self.control == "miss" or (self.control == "no-reload" and self.dips)
        self.dips += 1
        self.approach(x - 0.9, y, 24)
        h = z - 3.85 + 11.0 * bool(skip)
        self.add(0.19, x - 0.9, y, h + 0.38)
        self.add(0.14, x, y + 1.7, h - 0.32)
        self.add(0.16, x + 1.6, y, h)
        self.add(0.16, x, y - 1.6, h + 0.1)
        self.add(0.11, x - 0.9, y, h + 0.8)
        self.add(0.18, x, y, 25)

    def blot(self):
        x, y, _ = TOWEL
        z = 3.0 - 4.16 + 10.0 * (self.control == "no-blot")
        self.approach(x - 17, y + 8, 15)
        self.add(0.17, x - 17, y + 8, z)
        self.add(0.30, x - 3, y + 8, z - 0.5)
        self.add(0.28, x + 14, y + 7, z + 0.2)
        self.add(0.12, x + 18, y + 5, 9)
        self.add(0.2, x + 18, y - 7, 9)
        self.add(0.14, x + 13, y - 8, z)
        self.add(0.26, x - 4, y - 8, z - 0.4)
        self.add(0.22, x - 16, y - 10, z + 0.2)
        self.add(0.16, x - 18, y - 10, 14)

    def line(self, points, seconds):
        # A millimetre of lateral lead compensates for the nominal grasp angle.
        lift = {"high": 9.0, "light": 1.25}.get(self.control, 0.0)
        p = np.array(points, dtype=float) - [1.2, 0.75, -lift]
        self.approach(*p[0, :2], 6.0 + lift)
        self.add(0.105, *p[0])
        for q in p[1:]:
            self.add(seconds / (len(p) - 1), *q)
        self.add(0.105, *p[-1, :2], 6.0 + lift)

    def leaf(self, root, tip, rise, dt):
        root, tip = np.array(root), np.array(tip)
        v = tip - root
        side = rise * np.array([-v[1], v[0]]) / np.linalg.norm(v)
        self.line(
            [
                [*root, 0.32],
                [*(root + 0.24 * v + 0.46 * side), -1.75],
                [*(root + 0.49 * v + side), -4.12],
                [*(root + 0.70 * v + 0.9 * side), -2.6],
                [*(root + 0.87 * v + 0.45 * side), -0.36],
                [*tip, 0.59],
            ],
            dt,
        )

    def dot(self, x, y, z):
        self.line(
            [[x - 0.5, y, z + 0.55], [x, y + 0.65, z], [x + 0.48, y - 0.3, z + 0.28]],
            0.15,
        )


def study(control):
    hand = Study(control)
    flower = np.array([14.0, -7.0])
    hand.dip(28)
    hand.dot(*flower, -3.75)

    # Sweep the upper and lower pairs of wings in mirrored arcs.
    def wing(path, side):
        return [
            [73 + side * x - 0.13 * y, -15 + y + 0.13 * side * x, h] for x, y, h in path
        ]

    for sign in (-1, 1):
        hand.line(
            wing(
                [
                    (1, 0, 0.05),
                    (5, 9, -2.4),
                    (13, 16, -3.6),
                    (19, 16, -3.1),
                    (17, 10, -2.75),
                    (13, 7, -3.85),
                    (7, 4, -2.85),
                    (2, 0, -0.5),
                ],
                sign,
            ),
            0.74,
        )
    hand.dip(8)
    for sign in (1, -1):
        hand.line(
            wing(
                [
                    (2, -2, 0.02),
                    (8, -2, -2.9),
                    (14, -4, -3.8),
                    (15, -10, -2.6),
                    (10, -14, -2.6),
                    (6, -11, -3.6),
                    (2, -6, -0.5),
                ],
                sign,
            ),
            0.54,
        )
    hand.dip(6)
    # Each petal starts at the centre, fans at the outside and tapers on return.
    for angle, r in [
        (95, 21),
        (42, 22),
        (-10, 21),
        (-60, 20),
        (-111, 23),
        (-164, 22),
        (146, 20),
    ]:
        v = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        u = np.array([-v[1], v[0]])
        hand.line(
            [
                [*(flower + v * a + u * b), z]
                for a, b, z in [
                    (5, -1, 0.17),
                    (0.56 * r, -3, -1.9),
                    (0.84 * r, -3.4, -3.7),
                    (r, -1, -3.24),
                    (0.89 * r, 3.2, -3.15),
                    (0.58 * r, 3.7, -2.45),
                    (5.8, 1, 0.08),
                ]
            ],
            0.49,
        )
    hand.dip(4)
    # Put small accents into the wings and trail the antennae from the head.
    for x, y in [(55, -4), (61, -24), (85, -21), (86, 0.5)]:
        hand.dot(x, y, 0.12)
    hand.line(
        [
            [74, -10, 0.18],
            [73.6, -13, -0.51],
            [73, -16, -0.04],
            [72, -21, 0.02],
            [71, -26, 0.39],
            [71, -29, 0.55],
        ],
        0.41,
    )
    hand.line([[74, -11, 0.43], [73.5, -5, 0.59], [70, 0, 0.49]], 0.245)
    hand.line([[74, -11, 0.38], [77, -4, 0.56], [80, 0, 0.47]], 0.245)
    for x, y in [(11.4, -6), (14, -9), (16, -6.2)]:
        hand.dot(x, y, 0.35)
    hand.blot()
    hand.dip(23)
    hand.line(
        [
            [15, -20, 0.51],
            [17, -26, 0.2],
            [23, -36, 0.17],
            [31, -49, 0.21],
            [37, -61, 0.15],
            [40, -74, 0.35],
            [41, -89, 0.56],
        ],
        1.27,
    )
    hand.leaf([30, -48], [-8, -35], -4.1, 0.63)
    hand.leaf([35, -58], [61, -35], 4.8, 0.62)
    hand.leaf([40, -75], [12, -63], -3.9, 0.54)
    hand.approach(188, -32, 48)
    hand.add(0.35, 227, -34, 62)
    hand.add(1.55, 227, -34, 62)
    out = np.array(hand.rows)
    out[-1, 0] = np.ceil(out[-1, 0] * 10) / 10
    return out
