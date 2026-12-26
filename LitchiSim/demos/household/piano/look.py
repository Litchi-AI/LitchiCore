"""An 88-key rosewood console. Every key is parented to its own measured hinge."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

from demos.household.bead_sweeping.tools import rounded
from demos.household.watercolor.appearance import linear, texture
from demos.household.watercolor.lighting import render_study
from demos.industrial.insole_trimming.replay import Replay

from .scene import NOTES, PIVOT, WHITE, caps, model

JET = linear("131416")
GOLD = linear("d7ac5e")
LACQUER = linear("261c1b")
IVORY = linear("fcf9ed")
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
    f = ImageFont.truetype("timesbd.ttf", 78)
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
    shape([0, 157, 108], [1231, 6, 15], 0.7, linear("971931"), "rubber")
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
    sky.CreateIntensityAttr(57.0)
    sky.CreateColorAttr((0.81, 0.88, 1.0))
    for name, p, s, e, c in [
        ("Window", [-0.63, -0.3, 1.11], [0.88, 0.58], 3210.0, [1.0, 0.925, 0.805]),
        ("Fill", [0.67, -0.04, 0.74], [0.51, 0.89], 1480.0, [0.745, 0.879, 1.0]),
        ("Cove", [0, 0.59, 0.87], [1.4, 0.23], 2390.0, [1.0, 0.844, 0.57]),
        ("Front", [0.05, -0.9, 0.67], [1.26, 0.31], 880.0, [1.0, 0.89, 0.823]),
    ]:
        l = UsdLux.RectLight.Define(st, "/" + name)
        l.CreateWidthAttr(s[0])
        l.CreateHeightAttr(s[1])
        l.CreateIntensityAttr(e)
        l.CreateColorAttr(tuple(c))
        m = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*p), Gf.Vec3d(0.0, 0.0, 0.1), Gf.Vec3d(0.0, 0.0, 1.0)
        )
        UsdGeom.Xformable(l).AddTransformOp().Set(m.GetInverse())
    st.GetRootLayer().Save()


def camera(sc, t):
    # Each row gives time, eye, and target, in millimetres. Cuts fall between beats.
    paths = [
        [
            [0, 217, -1065, 1570, -29, -82, 158],
            [0.9, 128, -795, 1160, -55, -42, 142],
            [1.62, 34, -420, 803, -65, 26, 144],
        ],
        [
            [1.62, 96, 210, 402, -65, 23, 130],
            [3.6, -8, 174, 381, -75, 14, 128],
            [5.47, -172, 142, 343, -97, 14, 124],
        ],
        [
            [5.47, -451, 99, 211, -121, 20, 113],
            [6.86, -388, 82, 175, -126, 20, 111],
            [7.28, -384, 81, 176, -128, 17, 110],
        ],
        [
            [7.28, -171, -158, 620, -79, 0, 109],
            [9.25, -147, -83, 500, -79, 0, 112],
            [10.5, -60, -36, 416, -80, 10, 112],
        ],
        [
            [10.5, 276, 124, 237, -10, 30, 111],
            [11.78, 237, 97, 232, -38, 31, 111],
            [13.3, 282, 75, 254, -65, 22, 119],
        ],
        [
            [13.3, -155, -172, 456, -80, 26, 109],
            [13.97, -192, -238, 584, -77, 24, 124],
            [15, -185, -1095, 1535, -22, -90, 149],
        ],
    ]
    camera = np.zeros((len(t), 6))
    for path in paths:
        p = np.array(path)
        mask = (t >= p[0, 0]) & (t <= p[-1, 0])
        camera[mask] = PchipInterpolator(p[:, 0], p[:, 1:], axis=0)(t[mask])
    sc.camera(camera[:, :3] * MM, camera[:, 3:] * MM, 36, aspect=16 / 9, up=(0, 1, 0))
    op = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera").GetOrderedXformOps()[0]
    for i, row in enumerate(camera):
        if 1.62 <= t[i] < 7.28 or 10.5 <= t[i] < 13.3:
            mat = Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(*(row[:3] * MM)),
                Gf.Vec3d(*(row[3:] * MM)),
                Gf.Vec3d(0.0, 0.0, 1.0),
            )
            op.Set(mat.GetInverse(), i)
    sc.camera([-0.14, -0.92, 1.1], [-0.08, 0.01, 0.138], 51, aspect=16 / 9, name="Wide")


def shoot(d, folder, python, times=None, width=1440, spp=13, view="ReleaseCamera"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "console.usdc"
    hz = int(d["hz"])
    poses = d["poses"]
    t = np.arange(0, len(poses), hz // 25) / hz if times is None else np.asarray(times)
    frames = poses[np.rint(t * hz).astype(int)]
    m = model(hz)
    sc = Replay(path, m, frames, 25, worktop=linear("423f3c"))
    sc.box([0.0, 1.61, 0.5], [6.0, 0.06, 3.2], linear("636565"), "rubber")
    for side in [-1.0, 1.0]:
        sc.box([side * 1.89, 0.0, 0.5], [0.1, 4.0, 3.2], linear("3b3532"), "rubber")
        for j in range(50):
            sc.box(
                [side * 1.827, -1.6 + j * 0.067, 0.5],
                [0.036, 0.042, 3.2],
                linear("634938"),
                "casework",
            )
    sc.robots()
    cabinets(sc)
    camera(sc, t)
    sc.save()
    for (color, kind), mat in sc.palette.items():
        r = {"ivory": 0.253, "ebony": 0.30, "casework": 0.234, "metal": 0.265}.get(kind)
        if r:
            sh = UsdShade.Shader.Get(sc.s, mat.GetPath().AppendChild("surface"))
            sh.GetInput("roughness").Set(r)
    sc.s.GetRootLayer().Save()
    lamp(folder)
    return render_study(
        path,
        folder / "screen",
        len(t),
        python,
        view=view,
        size=(width, width * 9 // 16),
        samples=spp,
    )
