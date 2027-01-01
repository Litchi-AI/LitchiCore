"""Window-lit OVRTX replay of the recorded drive-and-pull trajectory.

Only materials, static dressing, lights and the camera are authored here. Every
body transform still comes from forward kinematics on the recorded poses.
"""

from pathlib import Path

import imageio_ffmpeg
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from demos.industrial.insole_trimming.replay import CERAMIC
from demos.industrial.measure_board.finishes import Shop, coords, planar, setup
from demos.industrial.measure_board.surfaces import BENCH, END, TIMBER
from demos.industrial.measure_board.tools import workshop
from demos.industrial.pull_nail.scene import M, model
from demos.industrial.pull_nail.simulate import FPS
from demos.industrial.pull_nail.tools import IRON, POLISH, ZINC, hammer, nail, plank
from litchisim.render.ovrtx.stage import render_usd

from . import bay, surfaces
from .film import camera

MAT = (0.027, 0.108, 0.091)
INSET = (0.127, 0.151, 0.162)
CAP = (0.41, 0.44, 0.465)


def worktop(sc, maps):
    """Replace the shared bench finish with one laminated top at real scale."""
    material = sc.coat(BENCH, "rubber")
    setup(sc, material, maps=maps["bench"])
    for prim in sc.s.Traverse():
        binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding()
        if prim.IsA(UsdGeom.Mesh) and binding.GetMaterialPath() == material.GetPath():
            mesh = UsdGeom.Mesh(prim)
            v = np.array(mesh.GetPointsAttr().Get())
            f = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            coords(mesh, planar(v, f, M * np.array(surfaces.BENCH_SPAN)))


def stamped_cap(sc, maps):
    """Waffle face 0.025 mm over the flat, level with the shared upset pattern."""
    n = 64
    a = np.arange(n) * 2 * np.pi / n
    xy = np.vstack(([0.0, 0.0], 4.8 * np.c_[np.cos(a), np.sin(a)]))
    f = np.c_[np.zeros(n, "i"), np.arange(n) + 1, (np.arange(n) + 1) % n + 1]
    parent = sc.anchor(sc.m.body("nail").id)
    mesh = sc.geo(M * np.c_[xy, np.full(n + 1, 33.725)], f, CAP, "metal", parent)
    coords(mesh, xy / 9.6 + 0.5)
    setup(sc, sc.coat(CAP, "metal"), maps=maps["cap"], metal=0.92)


def lighting(path):
    """A paned window at front right, a cool rim behind left and a real shop dome."""
    stage = Usd.Stage.CreateNew(str(path))
    dome = UsdLux.DomeLight.Define(stage, "/Shop")
    hdr = surfaces.DATA / "shop.hdr"
    dome.CreateTextureFileAttr(Sdf.AssetPath(hdr.as_posix()))
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateIntensityAttr(150.0)
    dome.CreateColorAttr((0.84, 0.95, 1.12))
    UsdGeom.Xformable(dome).AddRotateXYZOp().Set((90, 0, 140))

    def panel(name, azimuth, elevation, distance, aim, size, power, colour, shift=(0, 0)):
        a, e = np.deg2rad((azimuth, elevation))
        aim = np.array(aim)
        eye = aim + distance * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        area = UsdLux.RectLight.Define(stage, "/" + name)
        area.CreateWidthAttr(size[0])
        area.CreateHeightAttr(size[1])
        area.CreateIntensityAttr(power)
        area.CreateColorAttr(colour)
        look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim), Gf.Vec3d(0, 0, 1))
        slide = Gf.Matrix4d().SetTranslate(Gf.Vec3d(*shift, 0))
        UsdGeom.Xformable(area).AddTransformOp().Set(slide * look.GetInverse())

    # Low sun through the same window gives the tools and nail a readable shadow.
    sun = UsdLux.DistantLight.Define(stage, "/Sun")
    sun.CreateIntensityAttr(1050.0)
    sun.CreateAngleAttr(2.2)
    sun.CreateColorAttr((1.0, 0.86, 0.68))
    toward = -np.array([np.cos(0.68) * np.cos(-0.96), np.cos(0.68) * np.sin(-0.96), np.sin(0.68)])
    turn = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*toward))
    UsdGeom.Xformable(sun).AddTransformOp().Set(Gf.Matrix4d().SetRotate(turn))

    # Glazing bars divide the key, which gives the steel a legible reflection.
    for i in range(2):
        for j in range(3):
            shift = ((i - 0.5) * 0.40, (j - 1) * 0.36)
            panel(f"Pane{i}{j}", 308, 42, 1.45, (0, 0, 0.05), (0.36, 0.32), 5600.0, (1.0, 0.945, 0.86), shift)
    panel("Rim", 146, 27, 1.05, (0, 0, 0.08), (0.24, 0.62), 6500.0, (0.72, 0.85, 1.0))
    stage.GetRootLayer().Save()


def shoot(d, folder, python, *, frames=None, width=1920, spp=24, rig=None, view=None):
    if isinstance(width, bool) or int(width) != width or width <= 0 or width % 2:
        raise ValueError("width must be a positive even integer")
    # H.264 needs even dimensions on both axes, for example 1080 x 608.
    size = int(width), 2 * round(width * 9 / 32)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "nail.usdc"
    frames = np.arange(len(d["poses"])) if frames is None else np.asarray(frames)
    maps = surfaces.build((folder / "maps").resolve())

    sc = Shop(
        path, model() if rig is None else rig, d["poses"][frames], FPS, worktop=BENCH
    )
    worktop(sc, maps)
    sc.robots()
    plank(sc)
    setup(sc, sc.coat(TIMBER, ""), maps=maps["board"])
    setup(sc, sc.coat(END, ""), maps=maps["end"])
    if rig is not None:
        # Keep the mat and try square clear of the rear robot base.
        sc.parent = "/World/BenchTools"
        UsdGeom.Xform.Define(sc.s, sc.parent).AddTranslateOp().Set((0.345, 0, 0))
    workshop(sc)
    bay.dress(sc, maps)
    hammer(sc)
    nail(sc)
    stamped_cap(sc, maps)
    # The buffered meshes take these finishes when the stage is saved.
    sc.finishes.update(
        {
            (CERAMIC, ""): (0.301, {"maps": maps["shell"], "coat": 0.25}),
            (MAT, "rubber"): (0.43, {"maps": maps["mat"]}),
            (IRON, "metal"): (0.112, {"maps": maps["forged"], "metal": 0.92}),
            (INSET, "metal"): (0.112, {"maps": maps["forged"], "metal": 0.8, "rough": 0.6}),
            (POLISH, "metal"): (0.112, {"maps": maps["polished"], "metal": 0.97}),
            (ZINC, "metal"): (0.031, {"maps": maps["zinc"], "metal": 0.55}),
        }
    )

    eyes, targets, stops = (view or camera)(frames)
    sc.camera(eyes, targets, 32.0, aspect=16 / 9)
    cam = UsdGeom.Camera.Get(sc.s, "/World/ReleaseCamera")
    fstop = cam.CreateFStopAttr()
    focus = cam.CreateFocusDistanceAttr()
    for j in range(len(frames)):
        focus.Set(float(np.linalg.norm(targets[j] - eyes[j])), j)
        fstop.Set(float(stops[j]), j)
    sc.save()
    lighting(folder / "light.usda")
    return render_usd(
        path.resolve(),
        (folder / "screen").resolve(),
        start=0,
        end=len(frames) - 1,
        fps=FPS,
        resolution=size,
        samples=spp,
        python=python,
        environment=folder / "light.usda",
        studio_lights=False,
        background_color=None,
        texture_streaming=False,
        denoise=True,
        ffmpeg=Path(imageio_ffmpeg.get_ffmpeg_exe()),
    )
