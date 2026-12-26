"""Chrome, satin graphite, brass ferrules and a stepped oak plinth."""

import numpy as np
import trimesh as tm
from pxr import UsdGeom
from scipy.spatial.transform import Rotation

from demos.household.bead_sweeping.tools import rounded
from demos.household.watercolor.lighting import render_study
from demos.industrial.measure_board.finishes import Shop, lighting
from demos.industrial.measure_board.surfaces import BENCH
from litchisim.render.ovrtx.workshop import tube, verts

from .scene import CORD, DEPTH, EYE, HZ, RAD, SPAN, TOP, X, model

STEEL = (0.71, 0.747, 0.775)
GRAPHITE = (0.055, 0.078, 0.093)
OAK = (0.34, 0.148, 0.060)
BRASS = (0.762, 0.453, 0.167)
CORD_COLOR = (0.069, 0.064, 0.048)
RUBBER = (0.019, 0.021, 0.025)


def frame(sc):
    sc.finishes[OAK, ""] = (0.355, {"maps": "oak", "rough": 0.37, "coat": 0.32})
    sc.finishes[STEEL, "metal"] = (0.06, {"rough": 0.074, "metal": 0.972})
    sc.finishes[BRASS, "metal"] = (0.05, {"rough": 0.238, "metal": 0.92})
    sc.finishes[GRAPHITE, "metal"] = (0.17, {"rough": 0.33, "metal": 0.84})
    sc.parent = sc.anchor(sc.m.body("stand").id)
    w, h = SPAN * 2000, DEPTH * 2000
    rounded(sc, [0, 0, 10], [w + 34, h + 34, 10], 10, GRAPHITE, "metal", 1.2)
    rounded(sc, [0, 0, 15.45], [w + 37, h + 37, 1.8], 11, BRASS, "metal", 0.5)
    rounded(sc, [0, 0, 26.55], [w + 44, h + 44, 20.9], 12, OAK, bevel=2.35)
    for y in (-DEPTH, DEPTH):
        for x in (-SPAN, SPAN):
            sc.disk([x, y, 0.0025], 0.0125, 0.005, RUBBER, "rubber")
            sc.disk([x, y, 0.0385], 0.012, 0.003, BRASS)
            sc.disk([x, y, 0.0445], 0.0087, 0.009, GRAPHITE)
            sc.disk([x, y, 0.0503], 0.0072, 0.0026, BRASS)
            sc.disk([x, y, 0.0547], 0.0063, 0.0062, GRAPHITE)
            for z in (0.060, 0.286):
                sc.disk([x, y, z], 0.00495, 0.002, BRASS)
        path = [[-SPAN, y, 0.038]]
        for side in (-1, 1):
            for a in np.linspace(0, np.pi / 2, 16)[::-side]:
                path.append(
                    [
                        side * (SPAN - 0.012 + 0.012 * np.cos(a)),
                        y,
                        TOP - 0.012 + 0.012 * np.sin(a),
                    ]
                )
        path.append([SPAN, y, 0.038])
        sc.mesh(*tube(np.array(path), 0.0045, 32), GRAPHITE, "metal", smooth=True)
        for x in X:
            sc.disk([x, y, TOP], 0.0055, 0.007, BRASS, axis="x")
            sc.disk([x, y, TOP], 0.00565, 0.0026, GRAPHITE, axis="x")
            sc.disk([x, y, TOP - 0.0055], 0.00135, 0.003, BRASS)
    for j in range(5):
        sc.parent = sc.anchor(sc.m.body(f"ball{j}").id)
        sphere = tm.creation.icosphere(subdivisions=5, radius=RAD)
        sc.mesh(sphere.vertices, sphere.faces, STEEL, "metal", smooth=True)
        sc.disk([0, 0, RAD], 0.0022, 0.0013, STEEL)
        sc.disk([0, 0, RAD + 0.0007], 0.0013, 0.0013, BRASS)


def cables(sc, poses):
    ball = poses[:, 65:].reshape(-1, 5, 7)
    point = ball[:, :, :3] + EYE * Rotation.from_quat(
        ball[:, :, 3:].reshape(-1, 4), scalar_first=True
    ).as_matrix()[:, :, 2].reshape(-1, 5, 3)
    pivot = Rotation.from_quat(poses[:, 61:65], scalar_first=True)
    for j, x in enumerate(X):
        for side in (-1, 1):
            start = poses[:, 58:61] + pivot.apply([x, side * DEPTH, TOP])
            channel = None
            for k, (a, b) in enumerate(zip(start, point[:, j], strict=True)):
                # Draw the free length as a shallow span under gravity.
                chord = b - a
                length = np.linalg.norm(chord)
                down = np.array([0.0, 0.0, -1.0]) + chord * chord[2] / length**2
                sag = np.sqrt(max(0.0, CORD - length) * length * 3 / 8)
                f = np.linspace(0, 1, 14)[:, None]
                path = (
                    a + f * chord + 4 * f * (1 - f) * sag * down / np.linalg.norm(down)
                )
                v, faces = tube(path, 0.0004, 8)
                if channel is None:
                    channel = sc.geo(
                        None, faces, CORD_COLOR, "wire", "/World"
                    ).GetPointsAttr()
                channel.Set(verts(v), k)


def view(times, count):
    def smooth(f):
        x = np.clip(f, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    move = smooth((times - 0.05) / 2.65)
    start = np.array([0.016, 0, 0.158] if count == 1 else [0.028, 0, 0.135])
    focus = (1 - move[:, None]) * start + move[:, None] * [0, 0, 0.143]
    delta = np.c_[-0.135 + 0.222 * move, -0.694 + 0.231 * move, 0.176 - 0.091 * move]
    if count == 2:
        delta = np.c_[
            -0.147 + 0.210 * move, -0.464 + 0.084 * move, 0.045 + 0.041 * move
        ]
    return focus + delta, focus


def shoot(data, folder, python, width=1920, spp=24, times=None):
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "pendulum.usdc"
    if times is None:
        times = data["time"][: -1 : HZ // 25]
    poses = data["qpos"][np.rint(np.array(times) * HZ).astype(int)]
    sc = Shop(path, model(), poses, 25, worktop=BENCH)
    sc.robots()
    sc.parent = "/World"
    sc.box([0, 1.22, 0.28], [6, 0.11, 2.16], (0.073, 0.139, 0.143), "rubber")
    frame(sc)
    cables(sc, poses)
    eye, focus = view(np.array(times), int(data["count"]))
    sc.camera(eye, focus, 32.0, aspect=16 / 9)
    cam = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
    cam.CreateFStopAttr().Set(1190.0)
    focal = cam.CreateFocusDistanceAttr()
    for k, distance in enumerate(np.linalg.norm(eye - focus, axis=1)):
        focal.Set(float(distance), k)
    sc.save()
    lighting(folder / "desk.usda")
    return render_study(
        path,
        folder / "screen",
        len(times),
        python,
        size=(width, width * 9 // 16),
        samples=spp,
    )
