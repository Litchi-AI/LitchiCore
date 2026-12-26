"""Ceramic glaze, unglazed fracture surfaces, a moulded mallet and milled coins."""

import json

import numpy as np
import trimesh as tm
from pxr import UsdGeom
from scipy.spatial.transform import Rotation

from demos.household.bead_sweeping.tools import panels
from demos.household.watercolor.lighting import render_study
from demos.industrial.measure_board.finishes import Shop, lighting
from demos.industrial.measure_board.surfaces import BENCH
from litchisim.render.ovrtx.workshop import matrix, verts

from .scene import HEAD, MONEY, RADIUS, M, model
from .simulate import FPS
from .vessel import AXES, FEATURES, MID, WALL, Piece, incidence, unit

PINK = (0.895, 0.277, 0.337)
ROSE = (0.74, 0.114, 0.172)
BISQUE = (0.86, 0.764, 0.648)
INK = (0.021, 0.009, 0.012)
GOLD = (0.882, 0.512, 0.126)
SILVER = (0.698, 0.697, 0.644)
CORK = (0.419, 0.189, 0.071)
GRIP = (0.014, 0.019, 0.024)
BAND = (0.065, 0.135, 0.168)


def shell_surface(sc, piece):
    # Only the actual free edges get an unglazed rim, never the integration grid.
    xyz = []
    tri = []
    for f in piece.faces:
        j = len(xyz)
        xyz.extend(f)
        tri.extend([[j, j + i - 1, j + i] for i in range(2, len(f))])
    v, f = np.asarray(xyz), np.asarray(tri)
    for _ in range(2):
        v, f = tm.remesh.subdivide(v, f)
    rays = unit(v / MID)
    for side, radius, col in ((1, AXES, PINK), (-1, AXES - WALL, BISQUE)):
        v = (rays * radius - piece.com) * M
        mesh = sc.geo(v, f[:, ::side], col, "", sc.parent)
        mesh.SetNormalsInterpolation("vertex")
        mesh.CreateNormalsAttr(verts(side * unit(rays / radius)))
    _, outline = incidence(piece.faces)
    edges = np.array([[a, b] for _, a, b in outline])
    if len(edges):
        u = np.linspace(0.0, 1.0, 5)[None, :, None]
        points = unit((edges[:, 0, None, :] * (1 - u) + edges[:, 1, None, :] * u) / MID)
        wall = np.concatenate((points * (AXES - WALL), points * AXES), axis=1)
        links = np.array(
            [[[j, j + 1, j + 6], [j, j + 6, j + 5]] for j in range(4)]
        ).reshape(-1, 3)
        f = (np.arange(len(edges))[:, None, None] * 10 + links).reshape(-1, 3)
        sc.mesh(
            (wall.reshape(-1, 3) - piece.com) * M, f, (0.825, 0.704, 0.578), "rubber"
        )


def ceramic(sc, data, frames):
    for paint in (PINK, ROSE, INK):
        sc.finishes[paint, ""] = (0.089, {"rough": 0.195, "coat": 0.39})
    tracks = data["ceramic"][frames]
    for i, record in enumerate(json.loads(str(data["mesh"]))):
        q = tracks[:, i]
        alive = np.linalg.norm(q[:, 3:], axis=1) > 0.5
        if not alive.any():
            continue
        piece = Piece([np.array(f) for f in record["faces"]], record["trim"])
        sc.parent = f"/World/Pottery{i}"
        xform = UsdGeom.Xform.Define(sc.s, sc.parent)
        visible = xform.CreateVisibilityAttr()
        op = xform.AddTransformOp()
        for j, row in enumerate(q):
            visible.Set("inherited" if alive[j] else "invisible", j)
            if alive[j]:
                R = Rotation.from_quat(row[[4, 5, 6, 3]]).as_matrix()
                op.Set(matrix(R, row[:3]), j)
        shell_surface(sc, piece)
        details(sc, piece)


def covers(piece, ray):
    # Test a painted feature against the surviving portion of the shell.
    for polygon in piece.faces:
        sides = np.cross(polygon, np.roll(polygon, -1, axis=0)) @ ray
        if min(sides) >= -1.0e-9:
            return True
    return False


def details(sc, piece):
    ball = tm.creation.icosphere(subdivisions=4)

    def oval(pos, size, col, *, patch=None, spin=None, taper=0):
        v = np.array(ball.vertices)
        v[:, :2] *= 1 - taper * v[:, 2, None]
        v *= np.array(size)
        if spin is not None:
            v = v @ spin.T
        parent = sc.parent
        points = (v + pos - piece.com) * M
        faces = ball.faces
        if patch is None and col in (PINK, ROSE):
            # Unpainted inner faces of the moulded appendages.
            plain = np.linalg.norm(((v + pos) / AXES)[faces].mean(1), axis=1) < 0.982
            if plain.any():
                sc.mesh(points, faces[plain], BISQUE, "", parent, smooth=True)
                faces = faces[~plain]
        sc.mesh(points, faces, col, "", parent, smooth=True)

    for ix in piece.trim:
        kind, p, r, _ = FEATURES[ix]
        if kind == "ear":
            sign = np.sign(p[0])
            spin = Rotation.from_euler("y", sign * 0.24).as_matrix()
            oval(p, [11.0, 9.0, 16.7], PINK, spin=spin, taper=0.43)
            oval(
                np.array(p) + [0, -5.3, 1.4],
                [8.0, 4.5, 12.8],
                ROSE,
                patch=True,
                spin=spin,
                taper=0.43,
            )
        elif kind == "snout":
            oval(p, r, ROSE)
            for a in [-1, 1]:
                oval(
                    [7.3 * a, -84.0, -2.8],
                    [2.6, 1.0, 4.35],
                    (0.15, 0.018, 0.026),
                    patch=True,
                )
        else:
            oval(p, r, PINK)

    for a in [-1, 1]:
        x, z = 22.0 * a, 12.0
        y = -AXES[1] * np.sqrt(1 - (x / AXES[0]) ** 2 - (z / AXES[2]) ** 2)
        p = np.array([x, y, z])
        if not covers(piece, p):
            continue
        oval(p, [4.4, 4.0, 5.05], INK)
        oval(
            p + [-0.93, -3.46, 1.65],
            [1.16, 0.6, 1.13],
            (0.945, 0.957, 0.93),
            patch=True,
        )


def lathe(sc, rows, col, finish="", axis=2, n=64):
    a = np.arange(n) * 2 * np.pi / n
    v = np.vstack(
        [np.c_[x * np.cos(a), y * np.sin(a), np.full(n, z)] for z, x, y in rows]
    )
    if axis == 0:
        v = v[:, [2, 0, 1]] + [0, 0, 29.5]
    sc.mesh(v * M, panels(len(rows), n, caps=True), col, finish, smooth=True)


def hammer(sc):
    sc.parent = sc.anchor(sc.m.body("hammer").id)
    sc.finishes[GRIP, "rubber"] = (0.069, {"maps": "mould", "rough": 0.525})
    sc.finishes[CORK, ""] = (0.285, {"maps": "oak", "rough": 0.48})
    lathe(
        sc, [(x, r, r) for x, r in [(-46, 22.1), *HEAD, (48, 22.0)]], GRIP, "rubber", 0
    )
    for x in [-32.0, 32.0]:
        lathe(
            sc,
            [(x + u, r, r) for u, r in [(-1, 25.4), (0, 25.7), (0.9, 25.4)]],
            GRIP,
            "rubber",
            0,
        )
    lathe(
        sc,
        [
            (0, 11, 9),
            (7, 12, 9.8),
            (52, 13, 10),
            (65, 11.8, 9),
            (125, 10.1, 8.7),
            (163, 14, 13),
            (170, 14, 13),
        ],
        CORK,
    )
    lathe(
        sc,
        [
            (159, 12, 10.4),
            (161, 16, 14.0),
            (165, 18, 16.7),
            (173, 17.7, 16.3),
            (227, 17.8, 16.4),
            (262, 17.6, 16.0),
            (271, 19.2, 17.8),
            (275, 18, 17),
            (276, 16.0, 15.0),
        ],
        GRIP,
        "rubber",
    )
    for z in (166, 169, 266):
        lathe(
            sc,
            [
                (z, 17.6, 16.1),
                (z + 0.25, 18.22, 16.89),
                (z + 1.5, 18.22, 16.89),
                (z + 2.0, 17.6, 16.1),
            ],
            BAND,
            "rubber",
        )


def money(sc):
    for colour in (GOLD, SILVER):
        sc.finishes[colour, "metal"] = (
            0.053,
            {"rough": 0.27, "metal": 0.83, "maps": "mould"},
        )
    for i in range(MONEY):
        sc.parent = sc.anchor(sc.m.body(f"coin{i}").id)
        colour = SILVER if i % 3 == 2 else GOLD
        # An embossed rosette, struck border and the rolled rim.
        r = RADIUS
        rings = [
            (-0.89, 0.01),
            (-0.89, r - 1.0),
            (-1.13, r - 0.72),
            (-1.15, r - 0.29),
            (-0.95, r),
            (0.95, r),
            (1.15, r - 0.29),
            (1.13, r - 0.72),
            (0.89, r - 1.0),
            (0.89, 0.01),
        ]
        lathe(sc, [(z, x, x) for z, x in rings], colour, "metal")
        for sign in [-1, 1]:
            a = np.arange(20) * np.pi / 10
            h = np.where(np.arange(20) % 2 == 0, 5.86, 3.36)
            v = np.vstack(
                [
                    np.c_[h * k * np.cos(a), h * k * np.sin(a), np.full(20, z * sign)]
                    for k, z in [
                        (1.0, 0.85),
                        (0.91, 1.065),
                        (0.6, 1.086),
                        (0.03, 1.095),
                    ]
                ]
            )
            sc.mesh(v * M, panels(4, 20, caps=True)[:, ::sign], colour, "metal")
        a = np.arange(72) * np.pi / 36
        cog = tm.creation.box(extents=[0.07, 0.23, 1.5])
        v = np.vstack(
            [
                Rotation.from_euler("z", theta).apply(cog.vertices + [r, 0, 0])
                for theta in a
            ]
        )
        f = np.vstack([cog.faces + j * 8 for j in range(len(a))])
        sc.mesh(v * M, f, colour, "metal")


def edit(data):
    """Real time, then the same recording sampled more densely through impact."""
    if str(data["mode"]) != "break":
        return np.arange(0, len(data["poses"]), FPS // 25), 0
    main = np.arange(0, 804, 12)
    slow = np.r_[
        np.arange(288, 324, 3),
        np.arange(324, 366),
        np.arange(366, 450, 2),
        np.arange(450, 558, 4),
        np.arange(558, 714, 12),
    ]
    return np.r_[main, slow], len(main)


def view(t, cut):
    def ease(a, b):
        u = np.clip((t - a) / (b - a), 0.0, 1.0)[:, None]
        return u * u * (3.0 - 2.0 * u)

    target = np.full((len(t), 3), [39.0, 0.0, 163.0])
    delta = np.full_like(target, [-244.0, -638.0, 313.0])
    slide = ease(1.08, 1.67)
    target += slide * [-61, 0, -89]
    delta += ease(0, 1.12) * [46, 48, -17] + slide * [37, 20, 123]
    if cut:
        slide = ease(1.105, 1.37)
        high = ease(1.35, 2.33)
        target[cut:] = ([-48, 0, 82] + slide * [7, 10, -48] + high * [-2, -2, -15])[
            cut:
        ]
        delta[cut:] = (
            [-151.0, -282.0, 169.0] + slide * [-13, -52, 148] + high * [115, 141, 41]
        )[cut:]
    return (target + delta) * M, target * M


def shoot(data, folder, python, width=1920, spp=24, selection=None):
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "bank.usdc"
    poses = data["poses"]
    frames, cut = edit(data) if selection is None else selection
    sc = Shop(path, model(int(data["hz"]), {}), poses[frames], 25, worktop=BENCH)
    sc.robots()
    sc.parent = "/World"
    sc.box([0, 1.22, 0.28], [6, 0.11, 2.16], (0.132, 0.198, 0.206), "rubber")
    hammer(sc)
    ceramic(sc, data, frames)
    money(sc)
    eye, target = view(np.asarray(frames) / FPS, cut)
    sc.camera(eye, target, 32.0, aspect=16 / 9)
    cam = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
    stop = cam.CreateFStopAttr()
    focus = cam.CreateFocusDistanceAttr()
    for j in range(len(eye)):
        focus.Set(float(np.linalg.norm(target[j] - eye[j])), j)
        stop.Set(1270.0, j)
    sc.save()
    lighting(folder / "desk.usda")
    movie = render_study(
        path,
        folder / "screen",
        len(frames),
        python,
        size=(width, width * 9 // 16),
        samples=spp,
    )
    if selection is None and cut and str(data["mode"]) == "break":
        from .sound import mix

        return mix(movie, data, frames, cut)
    return movie
