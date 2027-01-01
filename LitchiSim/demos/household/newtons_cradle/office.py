"""Render-only furniture, fixed room lighting and local USD texture paths."""

from pathlib import Path
from shutil import copyfile

import numpy as np
import trimesh as tm
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from demos.household.bead_sweeping.tools import rounded
from demos.industrial.insole_trimming.replay import CARBON, CERAMIC, RUBBER, STEEL
from demos.industrial.measure_board.finishes import MAPS, TY, coords, setup
from demos.industrial.measure_board.surfaces import BENCH
from litchisim.render.ovrtx.workshop import tube

WALNUT = (0.18, 0.089, 0.048)
INK = (0.029, 0.043, 0.051)
PAPER = (0.69, 0.62, 0.49)
BOOKS = (
    (0.055, 0.126, 0.138),
    (0.302, 0.113, 0.057),
    (0.53, 0.452, 0.323),
    (0.086, 0.105, 0.119),
    (0.36, 0.248, 0.107),
)


def _group(sc, name):
    sc.parent = "/World/" + name
    UsdGeom.Xform.Define(sc.s, sc.parent)


def _shelves(sc):
    _group(sc, "Office")
    sc.finishes[WALNUT, ""] = (0.64, {"maps": "bench", "rough": 0.44})
    sc.box([0, 1.23, 0.55], [4.2, 0.06, 2.7], (0.38, 0.49, 0.465), "")
    # Full-height sides and shelves cut to the free spans between them.
    uprights = (-1.088, -0.548, 0.526, 1.088)
    felt = (0.276, 0.406, 0.397)
    sc.finishes[felt, ""] = (0.17, {"maps": "mould", "rough": 0.88})
    for x, width in ((-0.517, 0.038), (-0.025, 0.932), (0.481, 0.066)):
        sc.box([x, 1.194, 0.244], [width, 0.012, 0.534], felt, "")
    for x in uprights:
        sc.box([x, 1.046, -0.02], [0.024, 0.308, 1.56], WALNUT, "")
    for left, right in zip(uprights, uprights[1:]):
        for z in (-0.038, 0.526, 0.745):
            sc.box([(left + right) / 2, 1.046, z],
                   [right - left - 0.024, 0.308, 0.03], WALNUT, "")

    rng = np.random.default_rng(29)
    for x, n, base in ((-0.985, 10, -0.023), (0.554, 9, -0.023), (-0.35, 8, 0.76)):
        for i in range(n):
            w, h, d = rng.uniform([0.023, 0.216, 0.156], [0.052, 0.301, 0.195])
            face = rng.uniform(0.932, 0.959)
            color = BOOKS[rng.integers(len(BOOKS))]
            sc.box([x + w / 2, face + 0.001, base + h / 2], [w, 0.002, h], color, "")
            for side in (0.001, w - 0.001):
                sc.box([x + side, face + 0.002 + d / 2, base + h / 2],
                       [0.002, d, h], color, "")
            sc.box([x + w / 2, face + d / 2, base + h / 2],
                   [w - 0.004, d - 0.004, h - 0.005], PAPER, "")
            if i % 3:
                for dh in (0.018, h - 0.043, h - 0.049, h - 0.055):
                    sc.box([x + w / 2, face - 0.0001, base + dh],
                           [w * 0.67, 0.0002, 0.002], PAPER, "")
            x += w + 0.001


def _stationery(sc):
    _group(sc, "Journals")
    z = 0
    for i, (x, y, w, d, h) in enumerate(((-332, 251, 217, 149, 26),
                                          (-328, 248, 207, 141, 18))):
        cloth = (BOOKS[1], BOOKS[0])[i]
        for level in (z + 1, z + h - 1):
            rounded(sc, [x, y, level], [w, d, 2], 4, cloth)
        rounded(sc, [x, y, z + h / 2], [w - 5, d - 5, h - 4], 3, PAPER)
        rounded(sc, [x - w / 2 + 1.25, y, z + h / 2], [2.5, d, h - 4], 1, cloth)
        z += h
    # A flat elastic passes over the cover and returns between the endpapers.
    sc.box([-0.243, 0.248, 0.04445], [0.008, 0.141, 0.0009], INK, "rubber")
    for edge in (0.17705, 0.31895):
        sc.box([-0.243, edge, 0.0357], [0.008, 0.0009, 0.0184], INK, "rubber")

    _group(sc, "Cup")
    glaze = (0.152, 0.295, 0.288)
    sc.finishes[glaze, ""] = (0.11, {"rough": 0.22, "coat": 0.28})
    # Turn a hollow stoneware cup and sit each pencil on its inner floor.
    xy = np.array([-0.363, 0.379])
    profile = [[0, 0], [31, 0], [35, 2], [36, 6], [39, 96], [38, 98],
               [36, 99], [34, 98], [33, 95], [30, 10], [28, 8], [0, 8]]
    obj = tm.creation.revolve(np.array(profile) / 1000, sections=72)
    sc.mesh(obj.vertices + [*xy, 0], obj.faces, glaze, smooth=True)
    for i, a in enumerate((0.27, 1.56, 2.83, 4.28, 5.32)):
        axis = np.array([np.cos(a), np.sin(a)])
        tilt = (0.13, 0.18, 0.16, 0.16, 0.19)[i]
        origin = np.r_[xy + 0.010 * axis, 0.008 + 0.004 * tilt]
        direction = np.r_[tilt * axis, np.sqrt(1 - tilt**2)]
        height = (0.148, 0.165, 0.131, 0.162, 0.139)[i]
        for lower, upper, r, end, color in (
            (0, height, 0.0038, 0.0038, (INK, BOOKS[4], INK, BOOKS[1], INK)[i]),
            (height, height + 0.013, 0.0038, 0.00085, PAPER),
            (height + 0.013, height + 0.016, 0.00085, 0, INK),
        ):
            part = tm.creation.revolve([[0, lower], [r, lower], [end, upper], [0, upper]],
                                       sections=6)
            part.apply_transform(tm.geometry.align_vectors([0, 0, 1], direction))
            sc.mesh(part.vertices + origin, part.faces, color)


def _plant(sc):
    """Small ceramic pot with leaves growing from distinct points in the soil."""
    _group(sc, "Planter")
    center = np.array([-0.486, 0.529, 0])
    profile = [[0, 0], [44, 0], [46, 3], [59, 102], [60, 108],
               [58, 111], [54, 111], [53, 107], [40, 10], [0, 10]]
    pot = tm.creation.revolve(np.array(profile) / 1000, sections=64)
    sc.mesh(pot.vertices + center, pot.faces, (0.55, 0.458, 0.343), smooth=True)
    sc.disk(center + [0, 0, 0.095], 0.0511, 0.004, (0.059, 0.028, 0.013), "")
    greens = ((0.036, 0.091, 0.034), (0.064, 0.151, 0.062), (0.085, 0.18, 0.057))
    t = np.linspace(0, 1, 13)[:, None]
    i = np.arange(12)[:, None] * 3 + np.arange(2)
    i = i.ravel()
    faces = np.vstack([np.c_[i, i + 1, i + 3], np.c_[i + 1, i + 4, i + 3]])
    for j in range(17):
        a = j * 2.4
        forward = np.array([np.cos(a), np.sin(a), 0])
        side = np.array([-np.sin(a), np.cos(a), 0.24 * np.sin(7 * a)])
        h = 0.082 + 0.113 * j / 16
        length = 0.089 - 0.0033 * j
        root = center + 0.016 * forward + [0, 0, 0.097]
        stem = root + t**2 * 0.42 * length * forward + t * [0, 0, h * 0.67]
        sc.mesh(*tube(stem, 0.0013), greens[0], smooth=True)
        mid = stem[-1] + t * length * forward + (0.98 * t - 0.76 * t**2) * [0, 0, h]
        half = (0.021 + 0.005 * np.cos(a)) * (0.03 + np.sin(np.pi * t))
        left = mid + half * (side + [0, 0, 0.27])
        right = mid + half * (-side + [0, 0, 0.27])
        leaf = np.stack([left, mid, right], axis=1).reshape(-1, 3)
        sc.mesh(leaf, faces, greens[j % 3], smooth=True)


def room(sc):
    """Office wall and built-in bookcase beyond the rear of the worktop."""
    sc.finishes[CERAMIC, ""] = (0.094, {"maps": "mould", "coat": 0.09})
    sc.finishes[CARBON, ""] = (0.07, {"maps": "mould", "rough": 0.46})
    sc.finishes[RUBBER, "rubber"] = (0.077, {"maps": "rubber"})
    sc.finishes[STEEL, ""] = (0.06, {"maps": "metal", "metal": 0.72})
    _shelves(sc)
    _stationery(sc)
    _plant(sc)
    sc.parent = "/World"


def _local_asset(folder, file):
    source = Path(file)
    dest = folder / source.name
    if not dest.exists():
        copyfile(source, dest)
    return Sdf.AssetPath("./" + dest.name)


def thread(sc, color):
    # Suppress glints on the recorded 0.8 mm strands without widening them.
    setup(sc, sc.coat(color, "wire"), rough=0.67, metal=0.05)


def _polish(sc, folder, steel):
    # Smears modulate microfacet spread in ball space, never vertex positions.
    mat = sc.coat(steel, "metal")
    root = mat.GetPath()
    y, x = np.mgrid[-1:1:640j, -1:1:640j]
    grain = np.asarray(Image.open(MAPS / "metal_rough.jpg"), float)
    r = np.hypot((x - 0.14) * 1.65, y + 0.22 + 0.15 * x)
    ridges = np.exp(-5 * r**2) * (1 + np.cos(410 * r + 3 * y))
    rough = 14 + 0.135 * grain + 7 * ridges
    file = folder / "polish.png"
    Image.fromarray(rough.astype("uint8")).save(file)
    tex = UsdShade.Shader.Define(sc.s, root.AppendChild("Polish"))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", TY.Asset).Set(Sdf.AssetPath("./" + file.name))
    tex.CreateInput("sourceColorSpace", TY.Token).Set("raw")
    uv = UsdShade.Shader.Get(sc.s, root.AppendChild("UV"))
    tex.CreateInput("st", TY.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    tex.CreateOutput("r", TY.Float)
    surface = UsdShade.Shader.Get(sc.s, root.AppendChild("surface"))
    surface.GetInput("roughness").ConnectToSource(tex.ConnectableAPI(), "r")


def _stain(sc, folder, oak):
    # Map length along the board on both the face and the long edge.
    material = sc.coat(oak, "").GetPath()
    for prim in sc.s.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath() != material:
            continue
        mesh = UsdGeom.Mesh(prim)
        v = np.asarray(mesh.GetPointsAttr().Get())
        f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        tri = v[f]
        x, y, z = tri.transpose(2, 0, 1)
        a, b = np.diff(tri, axis=1).transpose(1, 0, 2)
        axis = np.argmax(abs(np.cross(a, b)), axis=1)[:, None]
        u = np.where(axis == 0, y, x) / 0.525 + 0.5
        t = np.where(axis == 2, 0.575 + y / 0.246, 0.69 + z / 0.139)
        t = np.where(axis == 0, 0.05 + (z - 0.026) / 0.246, t)
        coords(mesh, np.stack((u, t), axis=-1))

    # Reserve the lower strip of the atlas for cut ends.
    albedo = np.asarray(Image.open(MAPS / "oak_albedo.jpg"), float)
    row, col = np.mgrid[:96, :albedo.shape[1]]
    arc = np.hypot(row + 410, col - 935)
    rings = np.sin(0.49 * arc + 0.003 * col) ** 8
    albedo[-96:] *= (0.91 - 0.11 * rings[..., None])
    stained = albedo * [0.78, 0.73, 0.67]
    Image.fromarray(stained.astype("uint8")).save(folder / "oak_albedo.jpg", quality=96)
    gloss = Image.open(MAPS / "oak_rough.jpg").point(lambda x: x * 0.71)
    gloss.save(folder / "oak_rough.jpg", quality=96)


def _desktop(sc, folder):
    # Lightly limed walnut. Retain the bench pore and roughness maps at scale.
    pixels = np.asarray(Image.open(MAPS / "bench_albedo.jpg"), dtype=np.float32)
    pixels = pixels * [1.05, 1.16, 1.29] + [18, 20, 21]
    file = folder / "desktop.jpg"
    Image.fromarray(pixels.clip(0, 255).astype("uint8")).save(file, quality=96)
    source = sc.coat(BENCH, "rubber").GetPath().AppendChild("diffuseColor")
    shader = UsdShade.Shader.Get(sc.s, source)
    shader.GetInput("file").Set(Sdf.AssetPath("./" + file.name))


def local_maps(sc, oak, steel):
    """Make the look portable with its own take, including inherited Shop maps."""
    folder = Path(sc.s.GetRootLayer().realPath).parent
    for prim in sc.s.Traverse():
        attr = prim.GetAttribute("inputs:file")
        if attr and attr.Get() and Path(attr.Get().path).is_absolute():
            attr.Set(_local_asset(folder, attr.Get().path))
    _desktop(sc, folder)
    _stain(sc, folder, oak)
    _polish(sc, folder, steel)
    sc.s.GetRootLayer().Save()


def window(path):
    """World-fixed lights. No travelling highlights attached to the lens."""
    stage = Usd.Stage.CreateNew(str(path))
    dome = UsdLux.DomeLight.Define(stage, "/Daylight")
    dome.CreateTextureFileAttr(_local_asset(path.parent, MAPS / "shop.hdr"))
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateIntensityAttr(213.0)
    UsdGeom.Xformable(dome).AddRotateXYZOp().Set((90, 0, 125))
    sun = UsdLux.DistantLight.Define(stage, "/Sun")
    sun.CreateIntensityAttr(1225.0)
    sun.CreateColorAttr((1.0, 0.869, 0.714))
    sun.CreateAngleAttr(12.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set((17, -48, -4))
    for name, xyz, w, h, power, color in (
        ("Shelf", (-0.086, 0.964, 0.507), 0.74, 0.083, 9030, (1.0, 0.945, 0.836)),
        ("West", (-0.96, -0.82, 0.69), 0.39, 0.99, 2680, (0.89, 0.94, 1.0)),
        ("East", (-0.52, -1.08, 0.69), 0.36, 0.99, 2270, (0.89, 0.94, 1.0)),
        ("Lintel", (0.34, 0.28, 0.735), 0.69, 0.22, 1860, (1.0, 0.875, 0.72)),
        ("Fill", (0.86, -0.44, 0.37), 0.34, 0.74, 1050, (1.0, 0.95, 0.91)),
    ):
        area = UsdLux.RectLight.Define(stage, "/" + name)
        area.CreateWidthAttr(w)
        area.CreateHeightAttr(h)
        area.CreateIntensityAttr(power)
        area.CreateColorAttr(color)
        target = (-0.093, 1.19, 0.062) if name == "Shelf" else (0.0, 0.02, 0.136)
        aim = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*xyz), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)
        )
        UsdGeom.Xformable(area).AddTransformOp().Set(aim.GetInverse())
    stage.GetRootLayer().Save()
