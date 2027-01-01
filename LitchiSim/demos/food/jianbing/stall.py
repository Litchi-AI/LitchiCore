"""Rear prep ledge and fixed illumination for the food stall."""

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux

from demos.household.bead_sweeping.tools import rounded
from demos.household.toothpaste.objects import finish
from demos.household.watercolor.appearance import linear


def backbar(sc, ring):
    # The rear ledge starts beyond 350 mm. Side walls are outside the table.
    rng = np.random.default_rng(721)
    metal, edge, oak = map(linear, ("a6a5a0", "383835", "865030"))
    white, jade, red = map(linear, ("eee6d5", "274b47", "852d1b"))
    finish(sc, white, "", 0.23)
    finish(sc, metal, "metal", 0.31).GetInput("metallic").Set(0.91)

    def box(xyz, size, color, kind="metal", radius=1.4):
        rounded(sc, xyz, size, radius, color, kind)

    # A glazed backsplash, folded splash guard and a shallow service shelf.
    sc.box([0, 0.686, 0.45], [4.0, 0.03, 2.55], linear("55534a"), "rubber")
    sc.box([-1.04, -0.22, 0.37], [0.04, 1.92, 2.5], linear("8b8c7c"), "rubber")
    sc.box([0.0, -1.84, 0.37], [2.7, 0.04, 2.5], linear("887f6f"), "rubber")
    # A pane divider and folded edge trims close the left side of the cart.
    for y in (-192, 311, 617):
        box([-982, y, 202], [26, 27, 696], metal)
    for z in (71, 217, 384):
        box([-987, 260, z], [25, 856, 17], metal)
    for j in range(10):
        for i in range(-9, 10):
            c = linear(rng.choice(["86a499", "819e95", "8ca299", "839d94"]))
            finish(sc, c, "", 0.23)
            box([181 * i + 90 * (j % 2), 666, 45 + 90 * j], [179, 9, 88], c, "")
    box([0, 657, 54], [1640, 6, 108], metal)
    box([0, 650, 108], [1640, 18, 6], metal)
    for x in (-762, -332, 334, 762):
        box([x, 634, 304], [16, 30, 608], edge)
        box([x, 549, 250], [16, 181, 16], metal)
    box([0, 538, 272], [1650, 209, 28], oak, "rubber", 3)
    box([0, 434, 277], [1646, 3, 9], metal)
    box([0, 560, 250], [1380, 39, 16], white)
    for x in (-719, -212, 199, 719):
        sc.disk([x * 0.001, 0.652, 0.079], 0.004, 0.005, edge, "metal", "y")

    # Mise en place on a raised, rolled steel tray.
    box([-133, 510, 7], [1040, 235, 14], metal, radius=6)
    box([-133, 394, 12], [1032, 4, 18], metal)
    for x, y, z, count in [(-554, 490, 14, 6), (235, 494, 14, 4), (-194, 539, 286, 6)]:
        for k in range(count):
            p = np.array([x + rng.uniform(-2, 2), y, z + k * 15])
            ring(sc, p, [(0, 29), (4, 31), (8, 39), (25, 57), (43, 65),
                         (49, 66), (50, 64), (49, 62), (33, 55), (14, 39), (8, 25)], white)
            ring(sc, p, [(42, 65), (45, 66), (45, 65)], jade, closed=True)
    for x, y, r, h in [(-364, 501, 91, 180), (496, 497, 108, 217), (61, 539, 103, 95)]:
        p = [x, y, 14 if x < 400 else 0]
        ring(sc, p, [(0, r-5), (6, r), (h-5, r), (h-4, r+3),
                     (h, r+3), (h, r-2), (h-6, r-2), (6, r-2)], metal, "metal")
        ring(sc, p, [(h-1, r+2), (h+3, r+3), (h+6, r-8), (h+14, 17)], metal, "metal")
        ring(sc, p, [(h+12, 12), (h+18, 10), (h+25, 19), (h+31, 17)], edge, "rubber")
        for side in (-1, 1):
            box([x+side*(r+8), y, h-22+p[2]], [25, 45, 7], metal)

    # Condiment bottles in a wooden caddy, with coloured collars and fine tips.
    box([-158, 438, 23], [185, 100, 18], oak, "rubber")
    for y in (389, 487):
        box([-158, y, 45], [190, 6, 46], oak, "rubber")
    for x, h, c, cap in [(-216, 133, "64271a", red), (-155, 156, "af8243", white),
                         (-95, 124, "451f11", red)]:
        p = [x, rng.uniform(433, 444), 32]
        ring(sc, p, [(0, 24), (3, 28), (h-18, 28), (h-8, 25), (h, 16)], linear(c))
        ring(sc, p, [(h, 19), (h+11, 19), (h+13, 9), (h+43, 2)], cap)
        for z in (20, 25, h-32, h-27):
            ring(sc, p, [(z, 27), (z+1, 29), (z+2, 27)], linear(c), closed=True)


def lighting(folder):
    env = Usd.Stage.CreateNew(str(folder / "desk.usda"))
    dome = UsdLux.DomeLight.Define(env, "/Bounce")
    dome.CreateIntensityAttr(172)
    dome.CreateColorAttr((0.82, 0.90, 1.0))
    sky = UsdLux.DistantLight.Define(env, "/Daylight")
    sky.CreateIntensityAttr(570)
    sky.CreateAngleAttr(26)
    UsdGeom.Xformable(sky).AddRotateXYZOp().Set((-36, -42, 0))

    def softbox(name, position, target, size, power, tint):
        lamp = UsdLux.RectLight.Define(env, "/" + name)
        lamp.CreateWidthAttr(size[0])
        lamp.CreateHeightAttr(size[1])
        lamp.CreateIntensityAttr(power)
        lamp.CreateColorAttr(tint)
        aim = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        UsdGeom.Xformable(lamp).AddTransformOp().Set(aim.GetInverse())

    softbox("Window", (-0.76, 0.32, 0.73), (0, 0, 0.1), (0.75, 0.85), 3150, (0.87, 0.94, 1))
    softbox("Task", (0.24, -0.45, 0.83), (0, 0, 0.07), (0.88, 0.45), 3490, (1, 0.82, 0.62))
    softbox("Hood", (-0.04, 0.40, 0.43), (0, 0, 0.07), (0.96, 0.108), 3930, (1, 0.87, 0.68))
    softbox("Shelf", (-0.10, 0.32, 0.327), (-0.14, 0.50, 0.07), (1.03, 0.076), 945, (1, 0.79, 0.56))
    softbox("Lane", (-0.23, 0.29, 0.322), (0, 0, 0.07), (0.286, 0.064), 4700, (1, 0.96, 0.87))
    softbox("BounceCard", (0.32, -0.73, 0.43), (0, 0, 0.14), (0.45, 0.52), 1180, (0.96, 0.98, 1))
    env.GetRootLayer().Save()
