"""Static OVRTX staging for measured demonstrations. All distances are metres."""

from pathlib import Path

import numpy as np
import trimesh as tm
from pxr import Gf, Sdf, UsdShade
from scipy.spatial.transform import Rotation

from .workshop import BLACK, DARK, STEEL, Workshop

OAK = (0.52, 0.293, 0.134)
WALNUT = (0.225, 0.103, 0.045)
HONEY = (0.7, 0.391, 0.136)
CREAM = (0.822, 0.792, 0.713)
INK = (0.026, 0.079, 0.099)
TEAL = (0.024, 0.19, 0.18)
BRASS = (0.67, 0.37, 0.123)
CLAY = (0.594, 0.153, 0.067)
SAGE = (0.279, 0.44, 0.374)
NAVY = (0.019, 0.076, 0.13)
OLIVE = (0.111, 0.269, 0.063)


def shot(stage, name, eye, aim, fov, aspect, frame=None):
    """Override only the lens and transform, leaving the scene time untouched."""
    p = stage.OverridePrim("/World/" + name)
    look = np.subtract(aim, eye).astype(float)
    look /= np.linalg.norm(look)
    side = np.cross(look, [0, 0, 1])
    side /= np.linalg.norm(side)
    q = Rotation.from_matrix(np.column_stack((side, np.cross(side, look), -look))).as_quat()
    orient = (
        Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3].tolist()))
        if name.startswith("Cut")
        else Gf.Quatd(q[3], Gf.Vec3d(*q[:3]))
    )
    for key, kind, v in [
        ("xformOp:translate", "Double3", Gf.Vec3d(*eye)),
        ("xformOp:orient", "Quatf" if name.startswith("Cut") else "Quatd", orient),
        ("horizontalAperture", "Float", 24.0),
        ("verticalAperture", "Float", 24.0 / aspect),
        ("focalLength", "Float", 12.0 / aspect / np.tan(np.radians(fov / 2))),
    ]:
        attr = p.CreateAttribute(key, getattr(Sdf.ValueTypeNames, kind), custom=False)
        if frame == 0:
            attr.Clear()
        if frame is None:
            attr.Set(v)
        else:
            attr.Set(v, frame)


def oval(w, point, radii, color, angle=(0, 0, 0)):
    p = tm.creation.icosphere(subdivisions=2).apply_scale(radii)
    r = Rotation.from_euler("xyz", angle, degrees=True)
    w.mesh(r.apply(p.vertices) + point, p.faces, color, "", smooth=True)


def pottery(w, p, r, h, c, band=CREAM):
    profile = np.array(
        [
            (0, 0),
            (0.54, 0),
            (0.55, 0.09),
            (0.78, 0.23),
            (0.93, 0.58),
            (1, 0.95),
            (1, 1),
            (0.94, 1),
            (0.88, 0.61),
            (0.72, 0.32),
            (0.45, 0.17),
            (0, 0.17),
        ]
    )
    body = tm.creation.revolve(profile * [r, h], sections=64)
    w.mesh(body.vertices + p, body.faces, c, "", smooth=True)
    rim = tm.creation.torus(major_radius=r * 0.97, minor_radius=r * 0.031)
    w.mesh(rim.vertices + np.add(p, [0, 0, h]), rim.faces, band, "", smooth=True)


def container(w, x, y, z, radius, h, c):
    w.disk((x, y, z + 0.43 * h), radius, 0.86 * h, c, "")
    w.disk((x, y, z + 0.87 * h), radius * 0.92, h * 0.04, INK, "")
    w.disk((x, y, z + 0.94 * h), radius * 1.035, h * 0.105, OAK, "")
    w.disk((x, y, z + 0.999 * h), radius * 0.90, 0.002, HONEY, "")
    w.disk((x, y, z + 0.13 * h), radius * 1.004, 0.003, CREAM, "")
    w.disk((x, y, z + 0.74 * h), radius * 1.004, 0.002, CREAM, "")


def herbs(w, x, y, z, scale=1.0):
    pottery(w, [x, y, z], 0.073 * scale, 0.108 * scale, CLAY)
    w.disk([x, y, z + 0.096 * scale], 0.065 * scale, 0.007, WALNUT, "")
    for i in range(15):
        a = i * 2.4
        r = 0.03 + 0.045 * (i % 4) / 3
        h = 0.135 + 0.057 * (i % 5) / 4
        p = np.array([x, y, z]) + np.array([r * np.cos(a), r * np.sin(a), h]) * scale
        w.wire([[x, y, z + 0.09 * scale], p], 0.0015 * scale, OLIVE)
        oval(
            w,
            p,
            np.array([0.045, 0.013, 0.005]) * scale,
            [OLIVE, (0.221, 0.382, 0.116), (0.045, 0.157, 0.058)][i % 3],
            (12, -30 + i % 6 * 6, np.degrees(a)),
        )


def room(w, *, rear, top, direction=1, shop=False):
    """Shelves and storage along the back wall. The spectator side is open."""
    rng = np.random.default_rng(46)
    d = direction
    b = w.box
    b(
        [0, d * (rear + 0.04), 0.4],
        [6, 0.065, 3.4],
        (0.42, 0.51, 0.50) if shop else (0.672, 0.665, 0.576),
        "",
    )
    b([-1.64, 0, 0.3], [0.06, 5, 3], (0.40, 0.48, 0.5) if shop else (0.736, 0.734, 0.677), "")
    b([0, d * (rear - 0.216), top - 0.39], [3.35, 0.42, 0.76], NAVY if shop else TEAL, "")
    for j in range(10):
        x = (j - 4.5) * 0.329
        b([x, d * (rear - 0.434), top - 0.365], [0.32, 0.022, 0.665], DARK if shop else SAGE, "")
        b([x, d * (rear - 0.453), top - 0.134], [0.124, 0.016, 0.012], BRASS)
    b([0, d * (rear - 0.231), top - 0.021], [3.45, 0.455, 0.042], OAK if shop else WALNUT, "")
    if not shop:
        for j in range(10):
            for i in range(-11, 12):
                col = tuple(np.array((0.436, 0.568, 0.516)) * rng.uniform(0.9, 1.06))
                b(
                    [(i + 0.5 * (j % 2)) * 0.156, d * rear, top + 0.04 + j * 0.08],
                    [0.153, 0.015, 0.077],
                    col,
                    "",
                )
        for x in [-1.32, -0.86, -0.51, 0.73, 1.20]:
            herbs(w, x, d * (rear - 0.245), top, 0.87)
        for z in [top + 0.465, top + 0.83]:
            b([0, d * (rear - 0.11), z], [3.31, 0.23, 0.043], OAK, "")
            for x in [-1.05, 0.07, 1.05]:
                b([x, d * (rear - 0.047), z - 0.114], [0.029, 0.064, 0.205], BRASS)
            for i in range(13):
                x = i * 0.219 - 1.37
                p = [x, d * (rear - 0.115), z + 0.022]
                if i % 4 == 0:
                    for j in range(3):
                        pottery(w, np.add(p, [0, 0, 0.017 * j]), 0.08, 0.051, CREAM, NAVY)
                elif i % 4 == 1:
                    herbs(w, *p, 0.81)
                else:
                    container(w, *p, 0.065, rng.uniform(0.12, 0.21), [INK, CREAM, CLAY][i % 3])
        for x in [-0.263, -0.13, 0.006, 0.414]:
            container(
                w,
                x,
                d * (rear - 0.17),
                top,
                0.053,
                0.135 - 0.035 * np.sin(12 * x),
                [CREAM, INK][int(x > 0)],
            )
        b([-1.597, 0.06, 0.577], [0.031, 1.6, 1.28], (0.799, 0.878, 0.89), "window")
        sh = UsdShade.Shader.Get(
            w.s, w.coat((0.799, 0.878, 0.89), "window").GetPath().AppendChild("surface")
        )
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.21, 1.36, 1.45))
        for y in np.linspace(-0.74, 0.86, 6):
            b([-1.566, y, 0.58], [0.054, 0.032, 1.32], WALNUT, "")
        for z in [-0.067, 0.59, 1.22]:
            b([-1.561, 0.06, z], [0.053, 1.667, 0.035], WALNUT, "")


def stripe(w, p, size, colors, count):
    """A wood edge made of individually finished strips."""
    for i in range(count):
        w.box(
            np.add(p, [(i + 0.5 - count / 2) * size[0] / count, 0, 0]),
            [size[0] / count - 0.00035, size[1], size[2]],
            colors[i % len(colors)],
            "",
        )


def kitchen(w):
    b = w.box
    room(w, rear=1.485, top=0, direction=-1)
    b([0, 0, -0.882], [6, 6, 0.063], (0.222, 0.217, 0.19), "")
    b([0.0, 0.031, -0.46], [0.931, 1.081, 0.755], INK, "")
    for k in range(3):
        b([0.479, 0.031, -0.197 - 0.212 * k], [0.022, 1.062, 0.204], TEAL, "")
        b([0.499, 0.031, -0.149 - 0.212 * k], [0.021, 0.23, 0.012], BRASS)
        b([0.0, 0.58, -0.197 - 0.212 * k], [0.932, 0.027, 0.204], TEAL, "")
        b([0, 0.6, -0.149 - 0.212 * k], [0.245, 0.021, 0.012], BRASS)
    b([0, 0.031, -0.096], [1.007, 1.157, 0.014], WALNUT, "")
    # Set the serving dish outside of the hand and knife approach.
    pottery(w, [0.29, 0.422, 0.001], 0.108, 0.043, CREAM, TEAL)
    herbs(w, -0.334, -0.386, 0)
    for i, c in enumerate([INK, CREAM, TEAL]):
        container(w, -0.32, 0.087 + 0.146 * i, 0, 0.056, 0.173 - 0.022 * i, c)
    # Extend the existing support with a broad butcher-block edge.
    stripe(
        w,
        [0.003, 0.031, -0.055],
        [1.007, 1.155, 0.071],
        [OAK, (0.457, 0.235, 0.092), (0.433, 0.24, 0.11)],
        26,
    )


def drafting(w):
    room(w, rear=1.25, top=0.325, shop=True)
    b = w.box
    b([0, 0, -0.031], [5.2, 4, 0.04], (0.157, 0.197, 0.227), "")
    b([0, 0.785, 0.026], [3.41, 0.086, 0.064], INK, "")
    b([0, 0.668, -0.001], [3.18, 0.165, 0.009], (0.20, 0.252, 0.274), "")
    b([-1.512, 0, 0.036], [0.244, 2.46, 0.085], DARK, "")
    # A framed pegboard with hook-mounted rolls, guides, and component bins.
    b([0, 1.204, 0.883], [2.73, 0.097, 1.049], INK, "")
    b([0, 1.15, 0.889], [2.65, 0.015, 0.975], (0.171, 0.24, 0.262), "")
    for j in range(16):
        for i in range(-20, 21):
            w.disk([i * 0.063, 1.141, 0.433 + j * 0.059], 0.006, 0.004, BLACK, "", axis="y", n=8)
    for k in range(9):
        x = (k - 4) * 0.285
        c = [HONEY, TEAL, CREAM, CLAY][k % 4]
        b([x, 1.047, 0.417], [0.245, 0.205, 0.153], c, "")
        b([x, 0.942, 0.431], [0.133, 0.006, 0.059], CREAM, "")
        b([x, 0.938, 0.433], [0.054, 0.003, 0.009], INK, "")
        w.disk([x, 1.111, 0.896], 0.086, 0.049, c, "", axis="y")
        w.disk([x, 1.08, 0.896], 0.047, 0.022, CREAM, "", axis="y")
        w.disk([x, 1.06, 0.896], 0.012, 0.041, STEEL, axis="y")
        for j in range(3):
            b([x + (j - 1) * 0.058, 1.085, 0.658], [0.035, 0.078, 0.171], STEEL)
            b([x + (j - 1) * 0.058, 1.085, 0.623], [0.039, 0.083, 0.075], c, "")
    # Recessed green self-healing mat: print the grid below the dropped strip.
    b([0.36, 0, 0.32497], [0.485, 0.682, 0.00012], (0.019, 0.181, 0.151), "")
    line = (0.274, 0.51, 0.423)
    for i in range(-16, 17):
        width = 0.00074 if i % 5 == 0 else 0.00029
        b([0.36, i * 0.02, 0.325045], [0.467, width, 0.00002], line, "")
        if abs(i) < 12:
            b([0.36 + i * 0.02, 0, 0.325045], [width, 0.652, 0.00002], line, "")
    for side in [-1, 1]:
        b([0.36, side * 0.346, 0.303], [0.494, 0.012, 0.036], WALNUT, "")
    b([0.531, -0.087, 0.3264], [0.032, 0.452, 0.0026], BRASS)
    for i in range(86):
        l = 0.016 if i % 10 == 0 else 0.010 if i % 2 == 0 else 0.005
        b([0.516 + l / 2, -0.299 + 0.005 * i, 0.32774], [l, 0.0006, 0.00006], INK, "")
    for i in range(9):
        b(
            [0.277 + 0.003 * np.cos(i), 0.251 + 0.003 * np.sin(i), 0.326 + i * 0.002],
            [0.211, 0.136, 0.00185],
            [CREAM, (0.661, 0.394, 0.184), (0.644, 0.765, 0.776)][i % 3],
            "",
        )
    x, y = 0.521, 0.26
    w.disk([x, y, 0.373], 0.045, 0.096, INK, "")
    for j in range(15):
        a = j * 2.4
        w.wire(
            [[x, y, 0.351], [x + 0.042 * np.cos(a), y + 0.042 * np.sin(a), 0.471 + 0.014 * (j % 3)]],
            0.0046,
            [HONEY, CLAY, TEAL, STEEL][j % 4],
        )
    b([-0.29, 0, -0.0015], [0.306, 0.257, 0.006], DARK)
    for x in [-0.418, -0.159]:
        for y in [-0.104, 0.104]:
            w.disk([x, y, 0.004], 0.011, 0.008, STEEL, n=6)


def build_set(folder, demo, frames, *, aspect=16 / 9, fps=25):
    """Create an independent USD layer. Camera cuts are on source frame boundaries."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (demo + "_set.usdc")
    w = Workshop(path, frames)
    w.parent = "/World/Surroundings"
    if demo == "wax":
        kitchen(w)
    elif demo == "snip":
        drafting(w)
    elif demo == "steep":
        room(w, rear=1.97, top=-0.11)
    w.s.SetTimeCodesPerSecond(fps)
    w.s.SetFramesPerSecond(fps)
    set_camera(w.s, demo, frames, aspect, fps)
    w.flush()
    w.s.GetRootLayer().Save()
    return path


def set_camera(stage, demo, frames, aspect, fps):
    source = "envs/env_0/camera_source"
    if demo == "wax":
        camera = "CutCamera"
        shots = [
            (0, (1.37, 0.84, 0.85), (0.258, -0.055, 0.269), 48),
            (87, (0.773, 0.355, 0.315), (0.403, -0.034, 0.104), 34),
            (121, (0.731, 0.221, 0.178), (0.407, -0.005, 0.078), 29),
        ]
    elif demo == "snip":
        camera = "camera_overview"
        shots = [
            (0, (0.836, -1.049, 0.92), (0.092, 0, 0.486), 41),
            (20, (0.418, -0.235, 0.668), (0.278, -0.004, 0.54), 29),
            (63, (0.526, -0.423, 0.702), (0.284, -0.012, 0.443), 38),
        ]
    elif demo == "steep":
        camera = source
        shots = [
            (0, (0.236, -0.445, 0.462), (0.008, 0.006, 0.121), 34),
            (75, (1.121, -1.69, 1.014), (-0.025, 0.131, 0.046), 32),
            (156, (0.277, -0.539, 0.64), (-0.008, 0.012, 0.183), 34),
            (356, (1.02, -1.46, 0.899), (-0.019, 0.17, 0.024), 34),
            (421, (0.348, -0.58, 0.52), (0, 0.05, 0.149), 34),
        ]
    else:
        raise ValueError(demo)
    shots = [
        (round(start * fps / 25), eye, aim, fov)
        for start, eye, aim, fov in shots
        if round(start * fps / 25) < frames
    ]
    for i, (start, eye, aim, fov) in enumerate(shots):
        end = shots[i + 1][0] - 1 if i + 1 < len(shots) else frames - 1
        for t in (start, end):
            shot(stage, camera, eye, aim, fov, aspect, t)
