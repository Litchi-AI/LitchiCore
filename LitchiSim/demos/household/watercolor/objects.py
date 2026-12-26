"""A half-pan set, blotter, cup and one free brush. Positions in millimetres."""

import numpy as np
from pxr import Gf

from demos.household.bead_sweeping.tools import panels, rounded
from demos.household.courier_bag.export_replay import _points
from demos.household.toothpaste.objects import finish, lathe, profile

from .appearance import COLOURS, linear
from .scene import WELLS, M
from .tufts import COUNT, SOCKETS, TIPS, beam

CHARCOAL = linear("29272c")
GOLD = linear("d7a456")
BLUE = linear("153b84")


def palette(sc):
    sc.parent = sc.anchor(sc.m.body("tray").id)
    rounded(sc, [0, 0, -0.9], [206, 108, 9.2], 10.0, CHARCOAL, bevel=1.8)
    rounded(sc, [0, 0, 3.8], [205, 107, 2.8], 10.0, linear("18181d"), bevel=0.8)
    rounded(sc, [0, 0, 4.8], [201.6, 103.6, 1], 8.0, linear("262329"), bevel=0.35)
    finish(sc, CHARCOAL, "", 0.31)
    rng = np.random.default_rng(916)
    n = 56
    theta = 2 * np.pi * np.arange(n) / n
    for i, p in enumerate(WELLS):
        o = p * [1, 1, 0]
        # Raised moulded lip and slightly worn, concave watercolour cake.
        lip = profile(
            [
                (5.15, 9.45, 9.45),
                (5.72, 9.41, 9.41),
                (6.13, 9.03, 9.03),
                (6.19, 8.59, 8.59),
                (6.08, 8.33, 8.33),
                (5.28, 8.24, 8.24),
            ],
            n=n,
        )
        sc.mesh(
            (np.roll(lip, 2, axis=-1).reshape(-1, 3) + o) * M,
            panels(6, n),
            linear("111116"),
            smooth=True,
        )
        radii = np.linspace(8.27, 0.07, 25)[:, None]
        height = (
            6.5
            - 0.19 * (1.0 - (radii / 8.27) ** 2)
            + 0.055 * np.cos(theta * 4 + i) * np.sin(radii * 2.1)
            + 0.019 * rng.standard_normal((len(radii), n))
        )
        cut = np.stack([radii * np.cos(theta), radii * np.sin(theta), height], axis=2)
        c = linear(COLOURS[i])
        sc.mesh(
            (cut.reshape(-1, 3) + o) * M, panels(len(cut), n), c, "cake", smooth=True
        )
        finish(sc, c, "cake", 0.36)
    for x in (-76, 76):
        sc.disk([x * M, 0.053, 0.0033], 0.003, 0.032, CHARCOAL, "rubber", "x")


def utensils(sc, clean=False):
    sc.parent = sc.anchor(sc.m.body("cup").id)
    white = linear("f5f1e0")
    lathe(
        sc,
        [
            (0, 26),
            (2, 27.4),
            (84, 34.3),
            (85, 35),
            (86, 35.4),
            (87.6, 34.7),
            (88, 33.6),
            (87.1, 32.9),
            (85, 32.85),
            (5, 25.9),
            (3, 25),
        ],
        white,
        2,
    )
    sc.disk([0, 0, 0.048], 0.0297, 0.002, linear("978474"), "screen")
    sc.parent = sc.anchor(sc.m.body("blotter").id)
    for i in range(3):
        rounded(
            sc,
            [i * 0.22, 0, 0.5 + i],
            [94 - i * 0.26, 52 - i * 0.15, 0.975],
            1.1,
            white,
            "rubber",
        )
    if clean:
        return
    rng = np.random.default_rng(66)
    for i in range(19):
        theta = 2 * np.pi * np.arange(28) / 28
        r = 0.83 + 0.34 * rng.random(28)
        width = rng.uniform(1.3, 4.9)
        xy = np.stack(
            [r * width * np.sin(theta), 0.75 * r * width * np.cos(theta)], axis=1
        )
        v = np.c_[xy + rng.normal([3, 1], [9, 6]), np.full(len(r), 3.04 + 0.001 * i)]
        f = np.c_[np.zeros(26, int), np.arange(2, 28), np.arange(1, 27)]
        sc.mesh(
            v * M, f, linear(["e0a96a", "edd299", "dfa99e", "b1ac97"][i % 4]), "rubber"
        )


def handle(sc):
    sc.parent = sc.anchor(sc.m.body("brush").id)
    grip = profile(
        [
            (-46, 4.36, 4.36),
            (-42, 5.7, 5.6),
            (-37, 6.2, 5.86),
            (-34, 6.25, 5.9),
            (39, 6.25, 5.9),
            (48, 5.96, 5.7),
            (52, 4.92, 4.9),
            (53, 4.8, 4.8),
        ],
        power=0.51,
    )
    sc.mesh(
        grip.reshape(-1, 3) * M,
        panels(*grip.shape[:2], caps=True),
        BLUE,
        "lacquer",
        smooth=True,
    )
    finish(sc, BLUE, "lacquer", 0.26)
    lathe(
        sc, [(51, 4.7), (62, 4.75), (83, 3.68), (89, 3.02), (91, 2.33), (92, 0.3)], BLUE
    )
    lathe(sc, [(75, 4.2), (76, 4.12)], GOLD)
    for a, b, r in [
        (-74, -46, 4.4),
        (-74.35, -73.08, 4.51),
        (-47.8, -45.38, 4.57),
        (-54.3, -53.65, 4.48),
        (-52.7, -52.1, 4.48),
        (-51.1, -50.5, 4.48),
    ]:
        strip = profile(
            [
                (a, r - 0.15, r - 0.15),
                (a + 0.13, r, r),
                (b - 0.13, r, r),
                (b, r - 0.14, r - 0.14),
            ]
        )
        sc.mesh(
            strip.reshape(-1, 3) * M,
            panels(*strip.shape[:2], caps=True),
            GOLD,
            "metal",
            smooth=True,
        )
    finish(sc, GOLD, "metal", 0.225)


def hair(sc, young, bend, amount, pan, mixture=None):
    # Every tapered tuft follows its own beam mode in the recorded ferrule frame.
    _, mode = beam(young)
    rng = np.random.default_rng(44)
    n = 9
    theta = 2 * np.pi * np.arange(n) / n
    s = np.linspace(0.0, 1.0, len(mode))
    radius = (
        np.interp(
            s, [0, 0.45, 0.77, 0.91, 0.97, 1.0], [0.48, 0.52, 0.48, 0.41, 0.28, 0.014]
        )
        * M
    )
    rest = SOCKETS[:, None, :] + s[None, :, None] * (TIPS - SOCKETS)[:, None, :]
    direction = np.stack([np.zeros(n), np.cos(theta), np.sin(theta)], axis=1)
    f = panels(len(s), n, caps=True)[:, ::-1]
    color = np.array(linear(COLOURS[pan])) if pan >= 0 else np.zeros(3)
    for group, shade in enumerate(["854323", "844728", "6b3c22", "955531"]):
        which = np.where(np.arange(COUNT) % 4 == group)[0]
        base = np.array(linear(shade))
        c = tuple(base.tolist())
        surf = finish(sc, c, "hair", 0.37)
        faces = np.vstack([f + j * len(s) * n for j in range(len(which))])
        part = sc.geo(None, faces, c, "hair", sc.parent)
        scales = rng.uniform(0.96, 1.07, len(which))
        offset = (
            scales[:, None, None, None]
            * radius[None, :, None, None]
            * direction[None, None, :, :]
        )
        old = None
        for k, df in enumerate(bend):
            if mixture is None:
                wet = min(0.88, amount[k] / 3.4e-7)
            else:
                wet = 0.97 * (1 - np.exp(-amount[k] / 6.0e-9))
                color = mixture[k]
            value = base * (1.0 - wet) + color * wet * (0.32 + group * 0.055)
            surf.GetInput("diffuseColor").Set(Gf.Vec3f(*value.tolist()), k)
            if (
                old is not None
                and np.array_equal(old, df)
                and k + 1 < len(bend)
                and np.array_equal(bend[k + 1], df)
            ):
                continue
            old = df
            lines = rest[which] + mode[None, :, None] * df[which, None, :]
            pts = lines[:, :, None, :] + offset
            tangent = np.gradient(lines, axis=1)
            radial = np.cross(
                np.cross(tangent[:, :, None, :], direction), tangent[:, :, None, :]
            )
            radial /= np.maximum(
                1.0e-14, np.linalg.norm(radial, axis=-1, keepdims=True)
            )
            _points(part, pts.reshape(-1, 3), radial.reshape(-1, 3), k)
