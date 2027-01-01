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
from .prep_room import lighting, room


def _hands_shot(t):
    # Hold through all three strokes. The return stroke and turnover show
    # both arms; a short track then follows the loaded blade across the gap.
    if t < 3.76:
        return (-0.073, -0.194, 0.167), (0.016, 0.012, 0.043)
    if t < 6.26:
        return (-0.874, -1.464, 0.882), (-0.004, 0.121, 0.263)
    if t < 8.76:
        return (-0.148, -0.322, 0.222), (-0.008, 0.010, 0.034)
    if t < 11.26:
        u = np.clip((t - 8.76) / 1.30, 0, 1)
        cx = -0.070 - 0.208 * u**2 * (3 - 2 * u)
        return (cx - 0.139, -0.243, 0.382), (cx, 0.018, 0.047)
    return (-0.251, -0.239, 0.573), (-0.135, 0.002, 0.028)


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
        if view == "hands":
            eye, target = _hands_shot(t)
            focus = float(np.linalg.norm(np.subtract(eye, target)))
            cam.CreateFocusDistanceAttr().Set(focus, i)
            cam.CreateFStopAttr(900.0)
        elif view == "wide":
            eye, target = wide
        elif view != "board":
            if t < 4.02:
                eye, target = (-0.142, -0.295, 0.213), (0.006, 0.003, 0.026)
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
    env.s.SetFramesPerSecond(FPS)
    env.s.SetTimeCodesPerSecond(FPS)
    m, (model, art), _ = build(float(r["dt"]))
    env.pair(m, model, art, BASE)
    wood, pork, steel = maps(env.s, file)
    scene(env, wood, pork, steel)
    cleaver(env, steel)
    room(env)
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
        texture_streaming=False,
        path_tracing_caches=False,
        environment=lighting(source),
        studio_lights=False,
        max_bounces=5,
        python=Path(python) if python else None,
        device=device,
        write_png=frames is not None,
    )
