"""OVRTX views of measured robot, tool and material states."""

from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Gf, UsdGeom, Vt

from demos.food.lime_slicing.citrus import normals, points, surface
from demos.food.lime_slicing.surfaces import surfaces
from litchisim.engine.robot.panda_grasp import coupled_pose
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.workshop import Workshop, matrix

from .counter import cleaver, scene
from .materials import maps, plating
from .model import BASE, build
from .motion import FPS


def camera(s, view, aspect, indices):
    if view == "ego":
        return ego_camera(s, __file__, aspect, indices)
    cam = UsdGeom.Camera.Define(s, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.003, 30.0))
    cam.CreateHorizontalApertureAttr(24.0 * aspect)
    cam.CreateVerticalApertureAttr(24.0)
    cam.CreateFocalLengthAttr(38.0)
    op = cam.AddTransformOp()
    wide = ((-1.09, -1.85, 1.32), (-0.046, 0.12, 0.176))
    board = ((-0.146, -0.338, 0.792), (-0.095, -0.019, 0.018))
    for i, k in enumerate(indices):
        t = k / FPS
        eye, target = board
        if view == "wide" or (view == "hands" and t < 0.76):
            eye, target = wide
        elif view != "board":
            if t < 4.02:
                eye, target = (-0.142, -0.295, 0.213), (0.006, 0.003, 0.026)
                if view == "hands" and t < 1.53:
                    eye, target = (-0.398, -0.506, 0.378), (0.009, 0.051, 0.087)
                if t > 2.92:
                    eye, target = (0.114, -0.285, 0.254), (0.015, 0.015, 0.027)
            elif t < 6.66:
                eye, target = (-0.512, -0.612, 0.436), (-0.05, 0.103, 0.122)
            elif t < 8.31:
                eye, target = (-0.091, -0.278, 0.141), (-0.003, 0.019, 0.027)
            elif t < 10.02:
                eye, target = board
            elif t < 11.46 or view == "detail":
                eye, target = (-0.406, -0.362, 0.369), (-0.281, -0.047, 0.0)
            else:
                eye, target = (-0.172, -0.378, 0.742), (-0.095, -0.026, 0.042)
        op.Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0))
            .GetInverse(),
            i,
        )
        if view in ("wide", "board"):
            break


def export(file, r, indices, view, aspect):
    env = Workshop(file, len(indices))
    m, (model, art), _ = build(float(r["dt"]))
    env.pair(m, model, art, BASE)
    wood, pork, steel = maps(env.s, file)
    scene(env, wood, pork, steel)
    cleaver(env, steel)
    env.flush()
    camera(env.s, view, aspect, indices)
    d = mj.MjData(m)
    for i, (k, pieces) in enumerate(surfaces(r, indices)):
        coupled_pose(m, d, r["q"][k], r["v"][k])
        for j, op in env.links.items():
            op.Set(matrix(d.xmat[j], d.xpos[j]), i)
        x, f, uv = plating(pieces)
        if i == 0:
            mesh = surface(env.s, "/World/Strips", x, f, pork, uv)
            st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
        mesh.GetPointsAttr().Set(points(x), i)
        mesh.GetNormalsAttr().Set(points(normals(x, f)), i)
        mesh.GetFaceVertexCountsAttr().Set(
            Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")), i
        )
        mesh.GetFaceVertexIndicesAttr().Set(
            Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(), "i")), i
        )
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, "f")), i)
    env.s.GetRootLayer().Save()


def shoot(
    r,
    output,
    *,
    python,
    view="hands",
    frames=None,
    spp=12,
    width=1280,
    height=720,
    device="cuda:0",
):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(r["q"]))) if frames is None else frames
    source = output / (view + ".usdc")
    export(source, r, idx, view, width / height)
    return render_usd(
        source,
        output / view,
        start=0,
        end=len(idx) - 1,
        fps=FPS,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        max_bounces=5,
        python=Path(python) if python else None,
        device=device,
        write_png=frames is not None,
    )
