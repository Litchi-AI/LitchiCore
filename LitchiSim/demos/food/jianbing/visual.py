"""OVRTX playback. The surface and its material use measured layer states."""

from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, zoom

from demos.household.courier_bag.export_replay import _points
from demos.household.watercolor.appearance import linear, texture as texture
from demos.household.watercolor.lighting import render_study
from demos.industrial.insole_trimming.replay import Replay

from .batter import grid
from .kitchen import COUNTER, counter, kitchen, spreader, tile as tile
from .scene import RAD, M, make


def coating(sc, part, base, kind, is_egg):
    """Keep heat/setting and sub-millimetre grain in independent coordinates."""
    from shutil import copyfile

    from PIL import Image, ImageDraw

    from .surfaces import noise

    folder = Path(sc.s.GetRootLayer().realPath).parent
    shader_file = Path(__file__).with_name("hot_film.mdl")
    copyfile(shader_file, folder / shader_file.name)
    rng = np.random.default_rng(122 + int(is_egg))
    # Seeded material relief, anchored to the same 360 mm simulation grid.
    size = (2048, 2048)
    pore = Image.new("L", size)
    draw = ImageDraw.Draw(pore)
    for _ in range(11700 if is_egg else 24500):
        x, y = rng.uniform(0, size[0], 2)
        r = rng.uniform(0.4, 2.2) if rng.random() < 0.92 else rng.uniform(2.2, 5)
        draw.ellipse((x - r, y - r, x + r, y + r), int(rng.integers(130, 256)))
    pits = gaussian_filter(np.asarray(pore, dtype="f") / 255, 0.76)
    meal = noise(rng, size, 745)
    clusters = 0.6 * noise(rng, size, 63) + 0.4 * noise(rng, size, 176)
    tone = 0.53 + 0.085 * meal + 0.13 * clusters - 0.48 * pits
    dy, dx = np.gradient(0.26 * meal + 0.63 * clusters - 1.67 * pits)
    data = np.stack([tone, 0.5 - dx, 0.5 - dy], -1)
    name = kind + "_crumb.png"
    Image.fromarray(np.uint8(data[::-1].clip(0, 1) * 255)).save(folder / name, compress_level=1)
    mat = sc.coat(base, kind)
    shader = UsdShade.Shader.Define(sc.s, mat.GetPath().AppendChild("Film"))
    shader.SetSourceAsset("./hot_film.mdl", "mdl")
    shader.SetSourceAssetSubIdentifier("hot_film", "mdl")
    grain = shader.CreateInput("grain", Sdf.ValueTypeNames.Asset)
    grain.Set("./" + name)
    grain.GetAttr().SetColorSpace("raw")
    shader.CreateInput("egg", Sdf.ValueTypeNames.Bool).Set(is_egg)
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return UsdGeom.PrimvarsAPI(part).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )


def layer(sc, h, temp, *, setting=None, bed=None, is_egg=False, scale=2):
    x, y, dx = grid(h.shape[1])
    x = zoom(x, scale, order=1)
    y = zoom(y, scale, order=1)
    dx = x[0, 1] - x[0, 0]
    coord = np.c_[x.ravel(), y.ravel()]
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    n = len(x)
    tri = (i[:, None, None] + np.array([[0, 1, n + 1], [0, n + 1, n]])).reshape(-1, 3)
    tri = tri[(np.linalg.norm(coord[tri], axis=2).max(1) < (RAD - 1) * M)]
    base = linear("edb83d" if is_egg else "eed89e")
    kind = "egg" if is_egg else "batter"
    part = sc.geo(None, tri, base, kind, sc.anchor(sc.m.body("griddle").id))
    uv = np.zeros((x.size, 2), "f")
    st = coating(sc, part, base, kind, is_egg)
    substrate = (
        gaussian_filter(zoom(bed, scale, order=1), 0.6) if bed is not None else 0.0
    )
    for j, (hh, t) in enumerate(zip(h, temp, strict=True)):
        # The metal occludes dry cells. No target shape enters this mesh.
        # Supersample a weighted temperature to avoid a cold fringe.
        mass = gaussian_filter(zoom(hh, scale, order=1), 0.6)
        t = gaussian_filter(zoom(hh * t, scale, order=1), 0.6) / np.maximum(
            mass, 1.0e-10
        )
        z = substrate + mass - 0.00012 * np.exp(-mass / 0.00016)
        dv, du = np.gradient(z, dx)
        normals = np.c_[-du.ravel(), -dv.ravel(), np.ones(x.size)]
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        _points(part, np.c_[coord, z.ravel()], normals, j)
        uv[:, 0] = np.clip((t.ravel() - 22.0) / 77, 0.002, 0.998)
        if setting is not None:
            firmness = gaussian_filter(zoom(setting[j], scale, order=1), 0.6)
            uv[:, 1] = firmness.ravel()
        st.Set(Vt.Vec2fArray.FromNumpy(uv), j)


def cameras(sc, t):
    poses = np.array(
        [
            [0, 210, -529, 581, 5, 0, 105],
            [0.44, 202, -507, 524, 3, 0, 98],
            [1.53, 79, -298, 209, 7, -2, 83],
            [2.17, 73, -285, 226, 13, -6, 77],
            [3.5, 46, -344, 297, -7, -8, 78],
            [5.43, 42, -295, 382, 6, 10, 83],
            [6.81, 10, -252, 463, 0, 6, 85],
            [8.32, -60, -153, 559, 4, 0, 82],
            [8.8, -61, -150, 565, 4, 0, 82],
        ]
    )
    p = PchipInterpolator(poses[:, 0], poses[:, 1:])(t) * M
    sc.camera(p[:, :3], p[:, 3:], 35, aspect=16 / 9)
    sc.camera([0.35, -1.56, 1.065], [0, 0, 0.25], 33, aspect=16 / 9, name="Wide")
    # Re-centre the fitted stall direction on the active iron.
    sc.camera(
        [0.469, -0.114, 0.407],
        [0, 0, 0.066],
        38,
        aspect=16 / 9,
        name="Reference",
        up=(-0.205, 0.779, 0.542),
    )
    sc.camera([-0.06, -0.194, 0.60], [0, 0, 0.073], 36, aspect=16 / 9, name="Top")
    sc.camera([-0.492, 0.118, 0.395], [0, 0, 0.077], 36, aspect=16 / 9, name="Side")


VIEWS = {"contact": "ReleaseCamera", "wide": "Wide", "ego": "Reference", "top": "Top"}


def light(folder):
    scene = Usd.Stage.CreateNew(str(folder / "desk.usda"))
    dome = UsdLux.DomeLight.Define(scene, "/Ambient")
    dome.CreateIntensityAttr(118.0)
    fill = UsdLux.DistantLight.Define(scene, "/Skylight")
    fill.CreateIntensityAttr(230.0)
    fill.CreateAngleAttr(38.0)
    UsdGeom.Xformable(fill).AddRotateXYZOp().Set((14.0, 34.0, -9.0))
    source = UsdLux.RectLight.Define(scene, "/Canopy")
    source.CreateWidthAttr(1.12)
    source.CreateHeightAttr(0.12)
    source.CreateIntensityAttr(2320.0)
    source.CreateColorAttr((1.0, 0.932, 0.815))
    lamp = UsdGeom.Xformable(source)
    lamp.AddTranslateOp().Set((-0.058, 0.569, 0.39))
    lamp.AddRotateXYZOp().Set((-61.0, 0.0, 0.0))
    scene.GetRootLayer().Save()


def stage(folder, view="contact", times=None):
    d = np.load(folder / "record.npz")
    path = folder / "jianbing.usdc"
    q = d["qpos"]
    idx = (
        np.arange(0, len(q), 4)
        if times is None
        else np.rint(np.array(times) * 50).astype(int) * 2
    )
    sc = Replay(path, make(int(d["hz"])), q[idx], 25, worktop=COUNTER)
    sc.robots()
    counter(sc)
    kitchen(sc, float(d["plate_c"]) > 50)
    spreader(sc)
    layer(sc, d["h"][idx // 2], d["T"][idx // 2])
    cameras(sc, idx * 0.01)
    sc.save()
    light(folder)
    return path, len(idx)


def movie(folder, view, python):
    path, count = stage(folder, view)
    return render_study(
        path, folder / view, count, python, VIEWS[view], size=(1280, 720), samples=18
    )
