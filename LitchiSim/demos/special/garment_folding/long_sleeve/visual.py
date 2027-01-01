"""Export only measured robot and deformable coordinates in the E222 shot layout."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade
from scipy.interpolate import PchipInterpolator

from demos.food.dough_shaping.visual import arm_art, hand_art
from demos.food.lime_slicing.bar import Counter
from litchisim.core.asset_store import POINTER_HEADER

from ..visual import PLUM, Studio, array, matrix, normals
from . import laundry, textiles
from .motion import BASE, build


def camera_track(s, n):
    cam = UsdGeom.Camera.Define(s, "/World/ReleaseCamera")
    cam.ClearXformOpOrder()
    op = cam.AddTransformOp(opSuffix="follow")
    fl = cam.CreateFocalLengthAttr()
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.002, 50.0))
    cam.CreateHorizontalApertureAttr(32)
    cam.CreateVerticalApertureAttr(24)
    # frame, camera offset, target, clockwise roll, frame height at target
    # The full width of both sleeves remains visible through the initial grasp.
    keys = np.array(
        [
            [0, 0.180, -0.460, 1.29, -0.004, -0.019, 0.048, 0.105, 1.104],
            [27, 0.142, -0.416, 1.27, -0.006, -0.020, 0.031, 0.112, 1.092],
            [56, 0.036, -0.270, 1.21, -0.002, 0.014, 0.074, 0.097, 0.914],
            [90, -0.09, -0.184, 1.24, -0.013, 0.015, 0.037, 0.107, 0.774],
            [128, -0.164, -0.128, 1.23, 0.017, 0.006, 0.038, 0.113, 0.744],
            [164, -0.183, -0.109, 1.22, 0.047, 0.004, 0.049, 0.125, 0.721],
            [200, -0.127, -0.098, 1.22, 0.044, 0.004, 0.064, 0.136, 0.716],
            [235, -0.133, -0.077, 1.22, -0.044, 0.002, 0.048, 0.119, 0.698],
            [272, -0.216, -0.038, 1.21, -0.063, 0.002, 0.037, 0.112, 0.673],
            [309, -0.345, -0.026, 1.22, 0.000, 0.007, 0.107, 0.123, 0.688],
            [345, -0.384, 0.015, 1.21, 0.088, 0.001, 0.076, 0.114, 0.661],
            [365, -0.394, 0.025, 1.21, 0.104, 0.002, 0.070, 0.123, 0.680],
            [394, -0.465, 0.031, 1.21, 0.123, 0.001, 0.065, 0.126, 0.754],
            [410, -0.462, 0.051, 1.19, 0.119, 0.001, 0.064, 0.121, 0.760],
            [425, -0.469, 0.052, 1.21, 0.144, 0.001, 0.188, 0.127, 0.808],
            [451, -0.513, 0.047, 1.223, 0.068, 0.001, 0.203, 0.116, 0.867],
            [467, -0.491, 0.030, 1.225, -0.149, 0.002, 0.205, 0.118, 0.859],
            [487, -0.445, 0.026, 1.22, -0.382, 0.003, 0.202, 0.12, 0.814],
            [501, -0.407, 0.024, 1.225, -0.401, 0.003, 0.142, 0.102, 0.787],
            [518, -0.328, 0.021, 1.215, -0.415, 0.004, 0.059, 0.109, 0.754],
            [556, -0.291, 0.011, 1.21, -0.410, 0.006, 0.058, 0.116, 0.722],
            [598, -0.254, 0.006, 1.21, -0.407, 0.012, 0.053, 0.116, 0.799],
            [644, -0.289, 0.011, 1.228, -0.404, 0.008, 0.066, 0.119, 0.736],
            [681, -0.306, 0.013, 1.24, -0.368, 0.006, 0.062, 0.118, 0.676],
            [711, -0.319, 0.012, 1.22, -0.385, 0.008, 0.054, 0.109, 0.716],
            [750, -0.307, 0.016, 1.205, -0.386, 0.004, 0.059, 0.109, 0.758],
        ]
    )
    fun = PchipInterpolator(keys[:, 0], keys[:, 1:])
    for fr in range(n):
        dx, dy, dz, x, y, z, r, h = fun(fr)
        up = Gf.Vec3d(r, 1.0, 0.0)
        tgt = Gf.Vec3d(x, y, z)
        eye = tgt + Gf.Vec3d(dx, dy, dz)
        m = Gf.Matrix4d().SetLookAt(eye, tgt, up).GetInverse()
        op.Set(m, fr)
        fl.Set(float(24 * np.linalg.norm(eye - tgt) / h), fr)


def export(
    folder, *, view="hands", indices=None, aspect=4 / 3, output=None, station=None
):
    if station is not None and (view != "ego" or not np.isclose(aspect, 4 / 3)):
        raise ValueError("Calibrated surfaces require the 4:3 ego camera")
    path = Path(folder)
    with np.load(path / "states.npz") as record:
        q, v, x = record["q"], record["v"], record["x"]
        faces, panels = record["faces"], record["panel"]
        dt = float(record["dt"])
    frames = np.arange(len(q)) if indices is None else np.asarray(indices)
    q, v, x = q[frames], v[frames], x[frames]
    path = path if output is None else Path(output)
    file = path / f"{view}.usdc"
    scene = Studio(file, 25, len(q))
    stage = scene.s
    if station is None:
        texture_uv = textiles.jersey(scene.texture)
    if view == "ego":
        from litchisim.render.ovrtx.ego_camera import ego_camera

        from . import packing

        if station is None:
            if np.isclose(aspect, 16 / 9):
                laundry.camera(stage, frames)
            else:
                ego_camera(stage, __file__, aspect, frames)
            packing._workroom(scene, laundry=True)
        else:
            from . import atelier

            texture_uv = packing.fabric(scene.texture, registered=True)
            atelier.camera(stage, frames, aspect)
            atelier.room(scene, station)
    else:
        scene.dex = True
        scene.insert = True
        scene.stack_y = -0.408
        scene.workroom()
        # Keep the original hands table, mount plates, rule and receiving marks.
        textiles.worktop(scene, UsdGeom.Mesh.Get(stage, "/World/mesh224"))
        for a, first in enumerate([231, 242]):
            for j in range(first, first + 5):
                p = stage.GetPrimAtPath(f"/World/mesh{j}")
                UsdGeom.Xformable(p).AddTranslateOp().Set(
                    Gf.Vec3d(BASE[a][0] + 0.005, BASE[a][1] - (2 * a - 1) * 0.615, 0.0)
                )
        camera_track(stage, len(q))
    bar = Counter(SimpleNamespace(s=stage, folder=path))
    m, (model, hands), _ = build(dt)
    d = mj.MjData(m)
    links = {}
    # Trimesh may read an LFS pointer as an empty STL without raising.
    for mesh_path in {part[1] for part in hands}:
        with mesh_path.open("rb") as stream:
            if stream.read(len(POINTER_HEADER)) == POINTER_HEADER:
                raise ValueError(
                    f"Missing hand mesh {mesh_path.name}. "
                    "Run litchisim demo assets garment-folding --fetch"
                )
    hand_art(stage, m, links, bar, hands)
    for a in range(2):
        arm_art(stage, m, links, bar, model, BASE, a)
        bar.cylinder(
            [0, 0, 0.0125],
            0.027,
            0.025,
            (0.214, 0.226, 0.25),
            "steel",
            f"/World/a{a}_panda_link8",
        )
    if station is None:
        mat = scene.material(PLUM, "jersey")
        textiles.texture(mat, "normal", path / "jersey_normal.png")
        textiles.texture(mat, "roughness", path / "jersey_rough.png")
        textiles.handled(bar)
        laundry.finishes(bar)
        laundry.room(bar)
    # Retain the existing material and mesh names for the independent E222 environment overlays.
    scene.count = 667
    paper = (0.645, 0.668, 0.73) if station is not None else (0.955, 0.955, 0.925)
    surfaces = []
    for mask, tex, color, kind in [
        (panels < 3, texture_uv, PLUM, "jersey"),
        (panels == 3, None, paper, "paper"),
    ]:
        ids, index = np.unique(faces[mask].ravel(), return_inverse=True)
        tris = index.reshape(-1, 3)
        geom = scene.mesh(None, tris, color, kind, uv=tex)
        geom.SetNormalsInterpolation("vertex")
        surfaces.append((ids, tris, geom.CreatePointsAttr(), geom.CreateNormalsAttr()))
        if kind == "paper":
            mat = UsdShade.Material.Define(stage, "/World/finish29")
            sh = UsdShade.Shader.Define(stage, "/World/finish29/surface")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*color)
            )
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.61)
            if station is None:
                textiles.board(path, mat, geom)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    for i in range(len(q)):
        # MJ Warp geom_xpos is evaluated immediately before joint integration.
        d.qpos[:] = q[i] - dt * v[i] if frames[i] else q[i]
        mj.mj_kinematics(m, d)
        for link, op in links.items():
            op.Set(matrix(d.xmat[link].reshape(3, 3), d.xpos[link]), i)
        for ids, tri, pa, na in surfaces:
            p = x[i, ids]
            pa.Set(array(p), i)
            na.Set(array(normals(p, tri)), i)
    stage.GetRootLayer().Save()
    print(file, len(q), flush=True)
    return file, len(q)


def shoot(
    record,
    output,
    *,
    python,
    view="ego",
    spp=16,
    width=960,
    height=720,
    device="cuda:0",
    station=None,
):
    """Export only the recorded mesh and robot motion to a separate stage."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source, count = export(
        record, view=view, aspect=width / height, output=output, station=station
    )
    return render_range(
        source, output / view, 0, count - 1, width=width, height=height, spp=spp,
        python=python, device=device, station=station,
    )


def render_range(
    source, output, start, end, *, width, height, spp, python=None, device="cuda:0",
    station=None, write_png=False,
):
    """Render an inclusive range of an exported take at its native frame rate."""
    from litchisim.render.ovrtx.stage import render_usd

    view = source.stem
    lighting = {}
    if station is not None:
        from . import atelier

        if view != "ego":
            raise ValueError("Use the ego view with calibrated surfaces")
        light_path = source.parent / "overhead.usda"
        atelier.rig(light_path)
        lighting = {"environment": light_path, "studio_lights": False}
    else:
        light_path = source.parent / "daylight.usda"
        laundry.daylight(light_path)
        lighting = dict(environment=light_path, studio_lights=False,
                        texture_streaming=False, path_tracing_caches=False)
    return render_usd(
        source,
        output,
        start=start,
        end=end,
        write_png=write_png,
        fps=25,
        resolution=(width, height),
        samples=spp,
        max_bounces=5,
        denoise=True,
        device=device,
        python=python,
        **lighting,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--view", choices=("hands", "ego"), default="hands")
    p.add_argument("--render", type=Path, help="Render into this directory using OVRTX")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--ovrtx-python", type=Path)
    p.add_argument(
        "--station", type=Path, help="Local E222 surface maps for the 4:3 ego view"
    )
    args = p.parse_args()
    if args.render:
        print(
            shoot(
                args.path,
                args.render,
                view=args.view,
                width=args.width,
                height=args.height,
                spp=args.samples,
                device=args.device,
                python=args.ovrtx_python,
                station=args.station,
            )
        )
    else:
        export(
            args.path,
            view=args.view,
            aspect=args.width / args.height,
            station=args.station,
        )
