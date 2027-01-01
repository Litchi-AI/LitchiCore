"""An 88-key rosewood console. Every key is parented to its own measured hinge."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont as ImageFont
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade as UsdShade
from scipy.interpolate import PchipInterpolator as PchipInterpolator
from scipy.ndimage import gaussian_filter

from demos.household.bead_sweeping.tools import rounded
from demos.household.watercolor.appearance import linear, texture
from demos.household.watercolor.lighting import render_study as render_study
from demos.industrial.insole_trimming.replay import Replay
from litchisim.render.ovrtx.stage import render_usd

from .finishes import BENCH, finish
from .rack import _font
from .scene import NOTES, PIVOT, WHITE, caps, model
from .studio import room

JET = linear("131416")
GOLD = linear("d7ac5e")
LACQUER = linear("392625")
IVORY = linear("f3f0e6")
BLACK = linear("16171a")
WALNUT = linear("4b2b23")
MM = 0.001


def lacquer():
    rng = np.random.default_rng(436)
    h, w = 260, 3072
    y, x = np.mgrid[:h, :w].astype("f")

    def patch(s):
        a = gaussian_filter(rng.standard_normal(x.shape), s)
        return a / a.std()

    ph = y * 0.86 + 0.7 * patch((7, 144)) + 1.15 * np.sin(x / 345 + y / 55)
    m = (
        0.81
        + 0.09 * np.sin(ph)
        + 0.083 * patch((1, 56))
        + 0.081 * patch((3, 89))
        + 0.054 * patch((0.45, 6))
    )
    base = np.power(WALNUT, 1 / 2.2) * 255 * m[:, :, None]
    return Image.fromarray(np.clip(base, 0, 255).astype("uint8"))


def logo():
    img = lacquer()
    d = ImageDraw.Draw(img)
    ink = "#e6bd78"
    f = _font("timesbd.ttf", 78)
    for i, c in enumerate("LITCHI"):
        d.text((1536 + 85 * (i - 2.5), 146), c, font=f, anchor="mm", fill=ink)
    for s in [-1, 1]:
        d.line([1536 + s * 285, 147, 1536 + s * 441, 147], fill=ink, width=2)
    return img


def surface(sc, pts, img, tag, rough):
    c = linear("5f4632")
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    mesh = sc.geo(np.array(pts) * MM, faces, c, tag, sc.parent)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    f = Path(sc.s.GetRootLayer().realPath).with_name(tag + "_diffuseColor.png")
    img.save(f)
    texture(sc, mesh, uv, tag, c, rough).Set("./" + f.name)


def cabinets(sc):
    sc.parent = sc.anchor(sc.m.body("piano").id)

    def shape(p, size, r, c=JET, finish=""):
        rounded(sc, p, size, r, c, finish)

    for i in [-1, 1]:
        for j in [19, 388]:
            shape([i * 575, j, 2.75], [52, 37, 5.5], 4, BLACK, "rubber")
        shape([i * 652, 76, 87], [74, 188, 60], 3, LACQUER, "casework")
        shape([i * 617, 76, 117], [1.5, 178, 1], 0.27, GOLD, "metal")
    shape([0, 203, 33], [1380, 442, 55], 5, LACQUER, "casework")
    shape([0, -10, 63], [1228, 16, 16], 1.5, LACQUER, "casework")
    shape([0, -18.05, 63], [1228, 0.5, 1.4], 0.22, GOLD, "metal")
    shape([0, 95, 65], [1228, 185, 7], 0.62, JET)
    shape([0, 163, 87], [1232, 11, 51], 0.65, JET)
    shape([0, 157, 108], [1231, 6, 15], 0.7, linear("721c31"), "rubber")
    shape([0, 294, 128], [1375, 251, 135], 4.5, LACQUER, "casework")
    shape([0, 163, 151.5], [1248, 11, 71], 1.3, LACQUER, "casework")
    shape([0, 158, 118], [1248, 3, 1.45], 0.55, GOLD, "metal")
    shape([0, 164, 184], [1252, 15, 3.8], 1.2, JET, "casework")
    # A flush gold name and lacquered walnut inlay beneath the music ledge.
    art = logo()
    surface(
        sc,
        [[-363, 157.4, 119], [363, 157.4, 119], [363, 157.4, 181], [-363, 157.4, 181]],
        art,
        "plate",
        0.286,
    )
    for s in [-1, 1]:
        shape([s * 363.6, 157.3, 150], [1.12, 1.4, 62], 0.29, GOLD, "metal")
        for j in range(14):
            shape(
                [s * 492, 157.2, 127 + 3.55 * j], [219, 1.1, 1.4], 0.42, JET, "rubber"
            )
    # Recessed speaker fabric and brass-edged end mouldings.
    shape([0, 292.5, 195.4], [1381, 265, 11], 4, LACQUER, "casework")
    shape([0, 289, 201], [581, 9, 5.1], 1.7, JET, "casework")
    shape([0, 301, 201.3], [568, 6, 3], 1.5, GOLD, "metal")
    for s in [-1, 1]:
        shape([s * 496, 293, 201], [322, 180, 4], 11, JET, "rubber")
        for j in range(53):
            shape([s * (342 + 5.91 * j), 293, 203], [1.6, 159, 1.9], 0.65, BLACK)
    for j in range(4):
        x = -651
        y = 127 - 20 * j
        sc.disk([x * 0.001, y * 0.001, 0.1173], 0.009, 0.0015, GOLD, "metal", n=40)
        sc.disk([x * 0.001, y * 0.001, 0.1183], 0.008, 0.002, JET, "casework", n=40)
    sc.disk([-0.651, 0.035, 0.12], 0.014, 0.009, JET, "casework", n=56)
    sc.disk([-0.651, 0.035, 0.1244], 0.013, 0.00095, GOLD, "metal", n=56)
    sc.disk([-0.651, 0.035, 0.125], 0.012, 0.0008, BLACK, "metal", n=56)
    from .rack import paper

    for y, z in [(289, 206), (339, 384)]:
        shape([0, y, z], [404, 12, 10], 2.0, LACQUER, "casework")
    import trimesh

    for x in [-186, 0, 186]:
        v = trimesh.creation.box([0.022, 0.009, 0.198])
        v.apply_transform(trimesh.transformations.rotation_matrix(-0.272, [1, 0, 0]))
        sc.mesh(v.vertices + [x * 0.001, 0.319, 0.293], v.faces, LACQUER, "casework")
    surface(
        sc,
        [[-168, 284, 204], [168, 284, 204], [168, 342, 413], [-168, 342, 413]],
        paper(),
        "score",
        0.8,
    )
    shape([0, 283, 206], [399, 8, 8], 2.0, JET, "casework")
    shape([0, 278.6, 208.1], [394, 0.7, 1.5], 0.29, GOLD, "metal")
    for j in NOTES:
        sc.parent = sc.anchor(sc.m.body(f"key{j}").id)
        white = j in WHITE
        for n, (x, y, z, w, l, h) in enumerate(caps(j)):
            if white and n == 0:
                shape([x, y - PIVOT * 1000, z], [w, l, h], 0.76, IVORY, "ivory")
            elif white:
                shape(
                    [x, y - PIVOT * 1000 - 0.3, z],
                    [w, l + 0.6, h],
                    0.17,
                    IVORY,
                    "ivory",
                )
            else:
                shape([x, y - PIVOT * 1000, z], [w, l, h], 1.0, BLACK, "ebony")
                shape([x, y - PIVOT * 1000, -8.9], [w, l, 15.2], 0.4, JET, "rubber")
    sc.parent = "/World"


def lamp(folder):
    st = Usd.Stage.CreateNew(str(folder / "desk.usda"))
    sky = UsdLux.DomeLight.Define(st, "/Sky")
    sky.CreateIntensityAttr(125.0)
    sky.CreateColorAttr((0.78, 0.87, 1.0))
    sun = UsdLux.DistantLight.Define(st, "/Afternoon")
    sun.CreateAngleAttr(10.0)
    sun.CreateIntensityAttr(1320)
    sun.CreateColorAttr((1.0, 0.856, 0.684))
    sun_view = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(-1.77, 0.28, 1.29), Gf.Vec3d(0, 0, 0.1), Gf.Vec3d(0, 0, 1)
    )
    UsdGeom.Xformable(sun).AddTransformOp().Set(sun_view.GetInverse())
    for name, p, s, e, c in [
        ("Scores", [-0.22, 0.44, 0.83], [1.55, 0.16], 1840, [1.0, 0.84, 0.66]),
        ("Window", [-1.66, 0.085, 1.17], [1.16, 1.17], 4720, [0.82, 0.91, 1.0]),
        ("Bounce", [1.15, -0.44, 1.03], [0.81, 1.32], 2080, [0.94, 0.975, 1.0]),
        ("Ledge", [0.18, 0.73, 0.81], [1.14, 0.21], 3130, [1.0, 0.81, 0.59]),
    ]:
        l = UsdLux.RectLight.Define(st, "/" + name)
        l.CreateWidthAttr(s[0])
        l.CreateHeightAttr(s[1])
        l.CreateIntensityAttr(e)
        l.CreateColorAttr(tuple(c))
        aim = (0.0, 0.86, 0.14) if name == "Scores" else (0.0, 0.0, 0.1)
        m = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*p), Gf.Vec3d(*aim), Gf.Vec3d(0.0, 0.0, 1.0)
        )
        UsdGeom.Xformable(l).AddTransformOp().Set(m.GetInverse())
    st.GetRootLayer().Save()


def camera(sc, t):
    # Slow dolly moves in millimetres. Each shot lasts at least 2.5 s.
    shots = [
        (0, 2.8, [-526, -835, 1105], [-385, -718, 980], [-59, 151, 163]),
        (2.8, 5.9, [16, 222, 446], [-88, 212, 425], [-76, 15, 115]),
        (5.9, 8.6, [-474, 129, 257], [-449, 102, 224], [-132, 17, 113]),
        (8.6, 11.8, [57, -108, 524], [114, -79, 502], [-77, 16, 123]),
        (11.8, 15, [224, 204, 339], [314, 231, 411], [-72, 10, 134]),
    ]
    eye = np.empty((len(t), 3))
    target = np.empty_like(eye)
    for start, end, first, last, aim in shots:
        mask = (t >= start) & (t < end)
        u = (t[mask] - start) / (end - start)
        eye[mask] = first + u[:, None] * (np.array(last) - first)
        target[mask] = aim
    # Follow the release while keeping the last sounding keys in view.
    u = np.clip((t - 13.84) / 0.95, 0, 1)
    target += (u * u * (3 - 2 * u))[:, None] * [0, -52, 42]
    sc.camera(eye * MM, target * MM, 33, aspect=16 / 9)
    cam = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
    # USD lens dimensions are tenths of a stage unit. This stage uses metres.
    cam.CreateVerticalApertureAttr(0.24)
    cam.CreateHorizontalApertureAttr(0.24 * 16 / 9)
    cam.CreateFocalLengthAttr(cam.GetFocalLengthAttr().Get() * 0.01)
    aperture = cam.CreateFStopAttr()
    op = cam.GetOrderedXformOps()[0]
    for i in np.flatnonzero((t >= 8.6) & (t < 11.8)):
        mat = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*(eye[i] * MM)), Gf.Vec3d(*(target[i] * MM)), Gf.Vec3d(0, 1, 0)
        )
        op.Set(mat.GetInverse(), int(i))
    focus = cam.CreateFocusDistanceAttr()
    plane = target.copy()
    plane[t < 2.8] = [-76, 25, 108]
    for i, length in enumerate(np.linalg.norm(eye - plane, axis=1)):
        aperture.Set(4.0 if t[i] < 2.8 else 14.0, i)
        focus.Set(float(length) * MM, i)
    sc.camera([-0.14, -0.92, 1.1], [-0.08, 0.01, 0.138], 51, aspect=16 / 9, name="Wide")


def shoot(d, folder, python, times=None, width=1440, spp=13, view="ReleaseCamera"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "console.usdc"
    hz = int(d["hz"])
    poses = d["poses"]
    if times is None:
        t = np.arange(round(len(poses) * 30 / hz)) / 30
    else:
        t = np.asarray(times)
    frames = poses[np.rint(t * hz).astype(int)]
    m = model(hz)
    sc = Replay(path, m, frames, 30, worktop=BENCH)
    room(sc)
    sc.robots()
    cabinets(sc)
    camera(sc, t)
    sc.flush()
    finish(sc, LACQUER)
    sc.save()
    lamp(folder)
    return render_usd(
        path,
        folder / "screen",
        start=0,
        end=len(t) - 1,
        fps=30,
        resolution=(width, width * 9 // 16),
        samples=spp,
        camera_name=view,
        python=python,
        environment=folder / "desk.usda",
        studio_lights=False,
        texture_streaming=False,
        path_tracing_caches=False,
        denoise=True,
        write_png=True,
    )
