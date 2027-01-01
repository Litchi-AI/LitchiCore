"""OVRTX replay of the free remote, electrodes and both cells."""

from os.path import relpath
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom
from scipy.interpolate import PchipInterpolator

from demos.industrial.insole_trimming.replay import Replay, paired

from .finishes import finish
from .lid import keepers, panels
from .room import WALNUT, daylight, living_room
from .scene import make
from .spring_mesh import seat_mesh
from .terminal import CELL_END, SEAT, M, bearings, button, housing

black = (0.026, 0.030, 0.037)
rubber = (0.032, 0.036, 0.041)
rim = (0.047, 0.052, 0.059)
shadow = (0.004, 0.005, 0.008)
chrome = (0.53, 0.54, 0.56)
iron = (0.21, 0.22, 0.25)
copper = (0.83, 0.31, 0.061)
paper = (0.82, 0.825, 0.806)
ink = (0.033, 0.045, 0.068)

# Only the finished replay gets these tints. Keep the primitive defaults public.
_REPLAY_COLORS = {
    black: (0.034, 0.042, 0.052),
    rubber: (0.052, 0.061, 0.071),
    rim: (0.079, 0.093, 0.109),
    ink: (0.034, 0.088, 0.16),
}


def box(sc, center, size, c=black, f="", r=0):
    # Rounded housing edges from four circular corners on each face.
    if r <= 0:
        sc.box(np.array(center) * M, np.array(size) * M, c, f)
        return
    a, b, z = np.array(size) * 0.5
    a -= r
    b -= r
    n = 7
    ang = np.hstack([np.linspace(0, np.pi / 2, n) + i * np.pi / 2 for i in range(4)])
    base = np.array([[a, b], [-a, b], [-a, -b], [a, -b]]).repeat(n, axis=0)
    u = np.c_[np.cos(ang), np.sin(ang)]
    bevel = min(r * 0.65, z * 0.53)
    rings = [
        (-z, r - bevel),
        (-z + 0.25 * bevel, r - 0.25 * bevel),
        (-z + bevel, r),
        (z - bevel, r),
        (z - 0.25 * bevel, r - 0.25 * bevel),
        (z, r - bevel),
    ]
    v = np.vstack([np.c_[base + q * u, np.full(n * 4, h)] for h, q in rings])
    sc.mesh((v + center) * M, faces(len(rings), 4 * n), c, f, smooth=True)


def faces(n, m):
    i = np.arange((n - 1) * m)
    j = np.where(i % m == m - 1, i - m + 1, i + 1)
    a = np.arange(1, m - 1)
    cap = np.c_[a * 0, a, a + 1]
    return np.vstack(
        [np.c_[i, j, j + m], np.c_[i, j + m, i + m], cap[:, ::-1], cap + (n - 1) * m]
    )


def disk(sc, center, r, h, c=chrome, f="metal", axis="z"):
    sc.disk(np.asarray(center) * M, r * M, h * M, c, f, axis=axis, n=48)


def cells(sc, name):
    sc.parent = sc.anchor(sc.m.body(name).id)

    def strip(x0, x1, r, c, f="", r1=None):
        t = np.arange(64) * np.pi / 32
        v = np.vstack(
            [
                np.c_[np.full(64, x), rr * np.sin(t), -rr * np.cos(t)]
                for x, rr in [(x0, r), (x1, r if r1 is None else r1)]
            ]
        )
        sc.mesh(v * M, faces(2, 64)[:-124], c, f, smooth=True)

    disk(sc, [-0.60, 0, 0], 6.56, 48.9, chrome, "metal", "x")
    disk(sc, [-CELL_END / M + 0.06, 0, 0], 5.5, 0.12, chrome, "metal", "x")
    cap = button()
    triangles = faces(*cap.shape[:2])[:, ::-1].copy()
    sc.mesh(cap.reshape(-1, 3), triangles, chrome, "metal", smooth=True)
    disk(sc, [23.86, 0, 0], 3.7, 0.07, black, "", "x")
    strip(-CELL_END / M, -24.55, 6.6, ink, "", 7.1)
    strip(-24.55, 8.3, 7.10, ink, "jacket")
    strip(8.30, 8.64, 7.10, chrome, "metal")
    strip(8.64, 9.22, 7.10, black)
    strip(9.22, 22.72, 7.10, copper, "metal")
    strip(22.72, 23.35, 7.1, ink)
    strip(23.35, 23.85, 7.10, ink, "", 6.6)
    strip(-22.2, -21.82, 7.115, chrome, "wire")

    # Printed in the cell's material coordinates.
    def graphic(x, w, y, h, c=paper, skew=0):
        dy = np.linspace(y - h * 0.5, y + h * 0.5, 9)
        t = dy / 7.13
        v = np.vstack(
            [
                np.c_[mid + skew * (dy - y), 7.135 * np.sin(t), 7.135 * np.cos(t)]
                for mid in [x - w / 2, x + w / 2]
            ]
        )
        i = np.arange(8)
        sc.mesh(
            v * M,
            np.vstack([np.c_[i, i + 9, i + 1], np.c_[i + 1, i + 9, i + 10]]),
            c,
            "rubber",
        )

    for angle in [0, 15, -15]:
        graphic(18.8, 3.8, angle, 1, paper)
        graphic(18.8, 1, angle, 3.8, paper)
        graphic(-19.15, 3, angle, 0.72)
    for x in (-12.0, -7.2):
        for j in [-1, 1]:
            graphic(x + j * 1.2, 0.79, 0, 4.7, paper, -j * 0.30)
        graphic(x, 2.3, 0.25, 0.6)
    for x in [-1, 1.15, 3.3, 5.45]:
        graphic(x, 1.2, 0, 4.6, copper, 0.33)
    for i in range(17):
        graphic(-15 + i * 0.92, 0.20 + (i % 3) * 0.12, -5.2, 2.55)
    for x, w in [(-13.6, 3), (-8, 6), (-2, 4.1), (3.8, 5.6)]:
        graphic(x, w, 4.32, 0.35)
        graphic(x, w, 5.24, 0.24)


def unit(sc):
    sc.parent = sc.anchor(sc.m.body("remote").id)

    def block(*a):
        box(sc, *a)

    block([-68, 0, 4], [204, 46, 8], black, "rubber", 5.1)
    block([-68, 0, 6.6], [204.1, 46.1, 0.52], shadow, "", 4.8)
    block([-101, 0, 14.8], [138, 46, 14.4], rubber, "rubber", 4.4)
    for name, center, size, _ in housing():
        if name.startswith("seat"):
            block(center, size, rim, "rubber", 0.16)
        elif name.startswith("lip"):
            block(center, size, iron, "metal", 0.065)
        else:
            block(center, size, black, "", 0.42)
    for _, vertices in bearings():
        sc.mesh(vertices, faces(2, 4), iron, "metal")
    for _, center, size, _ in keepers():
        block(center, size, rim, "rubber", 0.18)
    for y in (-21.5, 21.5):
        block([0, y, 9.2], [56, 3, 2.4], rim, "", 0.72)
        block([-99, np.sign(y) * 22.96, 10.5], [130, 0.11, 0.53], shadow)
    for x in (-20, 20):
        for y in (-18.3, 0, 18.3):
            block([x, y, 12], [13, 2.3, 8], rim, "", 0.66)
    for sign in (-1, 1):
        y = -9 * sign
        block([27.34 * sign, y, 13.6], [3.72, 8, 11.2], iron, "metal", 0.5)
        block([25.34 * sign, y, 15.2], [0.28, 6.3, 7.2], chrome, "metal", 0.13)
        # The central pocket is empty all the way back to the end wall.
        for off in [-1, 1]:
            anchor = y + 8.29 * off
            block(
                [SEAT / M * sign, anchor, 18.68], [2.1, 0.98, 0.16], iron, "metal", 0.07
            )
            block(
                [SEAT / M * sign, anchor, 18.84],
                [1.2, 0.7, 0.16],
                chrome,
                "metal",
                0.06,
            )
        block([-12 * sign, y, 8.04], [4.2, 0.85, 0.068], chrome)
        block([12 * sign, y, 8.04], [4.2, 0.85, 0.068], chrome)
        block([12 * sign, y, 8.04], [0.85, 4.2, 0.068], chrome)
        for a in (-1, 1):
            block([0, y + a * 5.4, 8.14], [43, 0.44, 0.28], rim, "", 0.21)
    for x in (-156, -45):
        for y in (-15.6, 15.6):
            disk(sc, [x, y, 22.04], 2.5, 0.1, shadow, "rubber")
            disk(sc, [x, y, 22.08], 1.45, 0.12, iron, "metal")
            block([x, y, 22.18], [0.44, 2.4, 0.10], shadow)
            block([x, y, 22.18], [2.4, 0.44, 0.10], shadow)
    block([-78, 0, 22], [47, 19, 0.13], black, "rubber", 2.5)
    block([-78, 0, 22.09], [45, 17, 0.12], (0.054, 0.056, 0.064), "plate", 2.0)
    for i in range(34):
        block([-95 + i * 0.81, -2, 22.19], [0.18 + 0.12 * (i % 3), 5.15, 0.09], shadow)
    for j in range(3):
        block([-81, 2 + j * 1.45, 22.2], [24 - 5 * j, 0.45, 0.08], iron)
    for x in np.linspace(-148, -137, 7):
        block([x, 0, 22], [0.77, 18, 0.27], rim, "rubber", 0.35)
    sc.parent = sc.anchor(sc.m.body("cover").id)
    for name, center, size, _ in panels():
        bevel = 1.45 if name == "back" else 0.14 if name.startswith("tab") else 0.36
        block(center, size, rubber, "rubber", bevel)
    # Moulded thumb grip and the raised opening arrow on the outer face.
    for x in np.arange(-16, -3, 2):
        block([x, 0, 7.97], [0.97, 17, 0.42], rim, "rubber", 0.42)
    block([9, 0, 7.85], [7.0, 1.0, 0.18], rim, "rubber", 0.38)
    for side in (-1, 1):
        for y in np.arange(0.0, 3.35, 0.18):
            block([13 - y, side * y, 7.85], [1.1, 0.19, 0.18], rim, "rubber")
    for i in range(2):
        seat_mesh(sc, i)


def write_stage(folder):
    return _stage(folder, 50)


def _stage(folder, fps, frames=None):
    """Select recorded poses at source times. Never interpolate contact states."""
    folder = Path(folder)
    with np.load(folder / "record.npz") as data:
        q = data["qpos"]
        m = make(1 / int(data["hz"]), float(data["shift"]))
    if frames is None:
        frames = np.arange((len(q) - 1) * fps // 100 + 1)
    idx = np.rint(np.asarray(frames) * 100 / fps).astype(int)
    path = folder / "scene.usdc"
    sc = Replay(path, m, q[idx], fps, worktop=WALNUT)
    living_room(sc)
    sc.robots()
    unit(sc)
    cells(sc, "cell")
    cells(sc, "spare")

    contacts = finish(sc, (black, rubber, rim))
    for (color, _), material in sc.palette.items():
        if color in _REPLAY_COLORS:
            shader = material.GetSurfaceOutput().GetConnectedSource()[0]
            shader.GetInput("diffuseColor").Set(_REPLAY_COLORS[color])
    contacts.extend(sc.anchor(m.body(f"leaf{i}").id) for i in range(2))
    collection = Usd.CollectionAPI.Apply(sc.s.GetDefaultPrim(), "terminals")
    collection.CreateIncludesRel().SetTargets(contacts)
    t = np.asarray(frames) / fps

    # Smoothly move the framing from each pickup to the well. All three
    # shots use the same table coordinates and retain the other objects.
    shots = np.array(
        [
            # seconds, centre in mm, camera offset in mm
            [0, 20, -15, 20, 148, -338, 208],
            [0.51, 108, -82, 13, 76, -181, 91],
            [0.99, 108, -82, 13, 76, -181, 91],
            [1.5, 108, -82, 61, 90, -202, 117],
            [1.9, 45, -40, 55, 81, -184, 93],
            [2.32, 0, -9, 35, 57, -141, 78],
            [2.56, 0, -9, 18, 42, -105, 56],
            [3.5, 0, -9, 18, 42, -105, 56],
            [3.81, 5, -8, 22, 64, -141, 109],
            [4.32, 115, -18, 36, 105, -200, 135],
            [4.76, 142, -19, 13, 79, -167, 103],
            [5.2, 142, -19, 13, 79, -167, 103],
            [5.66, 135, -19, 62, 90, -190, 123],
            [6.1, 40, 1, 59, 59, -166, 94],
            [6.51, 2, 4, 25, 27, -130, 65],
            [6.98, 0, 3, 20, 27, -130, 65],
            [7.45, 0, 1, 17, 21, -78, 96],
            [8.5, 0, 1, 17, 21, -78, 96],
            [8.67, 5, 3, 19, 42, -104, 144],
            [9.02, 78, 51, 31, 80, -201, 140],
            [9.42, 105, 67, 13, 75, -169, 93],
            [9.85, 105, 67, 13, 75, -169, 93],
            [10.31, 105, 67, 65, 80, -183, 113],
            [10.7, 46, 26, 64, 61, -175, 112],
            [11.06, 7, 0, 32, 28, -158, 121],
            [11.41, 2, 0, 19, 12, -140, 105],
            [12.09, 0, 0, 18, 12, -140, 105],
            [12.52, -5, 0, 15, 52, -177, 134],
            [13.1, -59, 4, 14, 125, -295, 196],
        ]
    )
    framing = PchipInterpolator(shots[:, 0], shots[:, 1:] * M, axis=0)(t)
    target = framing[:, :3]
    eye = target + framing[:, 3:]
    sc.camera(eye, target, 29, name="Grip")
    # Keep Grip as the original uninterrupted comparison. Use an establishing
    # view for the pickup and a wider final reveal in the contact edit.
    opening = np.array([
        [0, 6, -16, 18, 120, -392, 233],
        [0.92, 57, -45, 15, 99, -311, 198],
        [1.55, 70, -52, 46, 86, -253, 157],
        [2.1, 15, -21, 46, 64, -187, 135],
        [2.45, 2, -9, 29, 44, -133, 78],
    ])
    start = t < 2.47
    first = PchipInterpolator(opening[:, 0], opening[:, 1:] * M, axis=0)(t[start])
    target[start] = first[:, :3]
    eye[start] = first[:, 3:] + target[start]
    # Leave both ends of the returning cell inside the frame as the finger presses.
    second = (t >= 5.5) & (t < 9.3)
    margin = np.interp(t[second], [5.5, 6.3, 8.6, 9.3], [0, 0.15, 0.15, 0])
    eye[second] += margin[:, None] * (eye[second] - target[second])
    end = t >= 12.42
    eye[end] = [1.08, -1.87, 1.14]
    target[end] = [0.146, -0.162, 0.25]
    sc.camera(eye, target, 29, name="ReleaseCamera")
    sc.camera([1.17, -1.45, 1.31], [0.145, -0.115, 0.28], 32, name="Wide")
    # A static view across the recessed negative contact. Keep all hands and
    # housing meshes present through approach, compression and load transfer.
    aim = np.array([-0.0234, -0.009, 0.01555])
    sc.camera(aim + [-0.012, 0.0133, 0.034], aim, 29, name="Spring", up=(0, 1, 0))

    aim2 = np.array([0.0234, 0.009, 0.01555])
    sc.camera(aim2 + [0.012, -0.0133, 0.034], aim2, 29, name="Return", up=(0, 1, 0))
    sc.camera([-0.096, -0.092, 0.087], [-0.017, 0, 0.019], 29, name="Seam")

    def pose(name):
        return sc.s.GetPrimAtPath("/World/" + name).GetAttribute("xformOp:transform")

    sc.camera(
        aim + [-0.019, 0.017, 0.049],
        aim + [0.005, 0, 0],
        29,
        name="Insert",
        up=(0, 1, 0),
    )
    close = pose("Insert").Get(0)
    cut = pose("ReleaseCamera")
    for frame in np.flatnonzero((t >= 2.47) & (t < 3.55)):
        cut.Set(close, int(frame))
    seam = pose("Seam").Get(0)
    for frame in np.flatnonzero((t >= 10.94) & (t < 12.42)):
        cut.Set(seam, int(frame))

    lens = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
    distance = lens.CreateFocusDistanceAttr()
    iris = lens.CreateFStopAttr()
    for i, time in enumerate(t):
        focus = target[i]
        stop = 15 if time < 2 else 22
        if 2.47 <= time < 3.55:
            focus, stop = aim + [0, 0, 0.003], 35
        if 10.94 <= time < 12.42:
            focus, stop = [-0.027, 0, 0.023], 22
        if time >= 12.42:
            stop = 4.8
        xf = np.asarray(cut.Get(i))
        # Lens attributes are tenths of a metre, so scale the f-number by 100.
        distance.Set(float((xf[3, :3] - focus) @ xf[2, :3]), i)
        iris.Set(stop * 100.0, i)
    sc.save()
    return path, len(idx)


def lights(folder):
    return daylight(folder)


def render(
    path,
    out,
    count,
    python,
    view="ReleaseCamera",
    *,
    start=0,
    resolution=(1152, 720),
    samples=12,
):
    return _render(path, out, count, python, view, start, resolution, samples, False)


def _render(path, out, count, python, view, start, resolution, samples, keep_png):
    import imageio_ffmpeg

    from litchisim.render.ovrtx.stage import render_usd

    video = render_usd(
        path.resolve(),
        out.resolve(),
        start=start,
        end=start + count - 1,
        fps=Usd.Stage.Open(str(path)).GetTimeCodesPerSecond(),
        resolution=resolution,
        samples=samples,
        denoise=True,
        camera_name=view,
        python=python,
        write_png=keep_png,
        studio_lights=False,
        texture_streaming=False,
        path_tracing_caches=False,
        ffmpeg=Path(imageio_ffmpeg.get_ffmpeg_exe()),
        light_scale=0.9,
        environment=path.with_name("lighting.usda"),
    )

    # The shared worker exports absolute sublayers. Make this replay portable
    # together with its lighting, stage and the stage-local maps.
    layer = Sdf.Layer.FindOrOpen(str(out.resolve() / "render.usda"))
    layer.subLayerPaths = [
        Path(relpath(item, out.resolve())).as_posix() for item in layer.subLayerPaths
    ]
    layer.Save()
    return video


def movie(folder, view, python):
    path, count = write_stage(folder)
    lights(folder)
    if view == "paired":
        close = render(path, folder / "contact", count, python)
        wide = render(path, folder / "wide", count, python, "Wide", samples=7)
        return paired(wide, close, folder / "film")
    key = {
        "wide": "Wide",
        "contact": "ReleaseCamera",
        "grip": "Grip",
        "spring": "Spring",
    }[view]
    return render(path, folder / "film", count, python, key)
