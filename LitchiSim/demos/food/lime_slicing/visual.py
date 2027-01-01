"""OVRTX playback. Geometry comes from the recording, including the blade pose."""

from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt

from litchisim.engine.robot.panda_grasp import coupled_pose
from litchisim.render.ovrtx.hand_pair import hands
from litchisim.render.ovrtx.stage import render_usd

from .arms import BASE, FPS, OFFSETS, PAD, START, SWITCH, build
from .bar import AQUA, BLACK, LIGHT, STEEL, Counter
from .citrus import Citrus, coordinates, normals, points
from .finishes import FreshLimes, JuiceCounter, whorl
from .geometry import CENTERS, wedge
from .photography import lighting, photograph
from .surfaces import material_mesh, surfaces


def matrix(r, p):
    a = np.eye(4)
    a[:3, :3], a[:3, 3] = r, p
    return Gf.Matrix4d(a.T.tolist())


def camera(stage, view, ratio, samples):
    cam = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.003, 50.0))
    cam.CreateHorizontalApertureAttr(24.0 * ratio)
    cam.CreateVerticalApertureAttr(24.0)
    fov = {"wide": 35.0, "board": 39.0, "hands": 33.0, "detail": 30.0}[view]
    cam.CreateFocalLengthAttr(12.0 / np.tan(np.radians(fov) / 2.0))
    op = cam.AddTransformOp()
    for i, k in enumerate(samples):
        if view == "wide":
            eye, center = (-1.31, -1.59, 1.48), (0.05, 0.11, 0.18)
        elif view == "board":
            eye, center = (-0.051, -0.263, 0.771), (-0.051, 0.0, 0.009)
        else:
            u = np.clip(
                (k / FPS - SWITCH + 0.12) / (START[1] - SWITCH + 0.24), 0.0, 1.0
            )
            origin = np.r_[
                CENTERS[0] + np.diff(CENTERS, axis=0)[0] * u * u * (3 - 2 * u), 0.0
            ]
            center = origin + [-0.032, 0, 0.028]
            eye = origin + [-0.204, -0.193, 0.207]
            if view == "hands":
                if k < 20 or k >= 428:
                    eye, center = (-1.07, -1.36, 1.12), (-0.037, 0.08, 0.18)
                elif k < 65 or 145 <= k < 250 or k >= 385:
                    center = origin + [0.026, 0.043, 0.129]
                    eye = origin + [-0.429, -0.475, 0.408]
                elif 305 <= k < 352:
                    center = origin + [0.02, 0.031, 0.080]
                    eye = origin + [-0.196, -0.445, 0.198]
        op.Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*center), Gf.Vec3d(0.0, 0.0, 1.0))
            .GetInverse(),
            i,
        )
        if view not in ("detail", "hands"):
            break


def assembly(s, m, model, bar):
    links, tools = {}, []
    dex = m.nq > 14
    if dex:
        model, art = model
        hands(s, m, art, bar.mesh, links)
    for i in range(2):
        for j in range(9):
            link = f"panda_link{j}"
            name = f"a{i}_" + link
            parent = "/World/" + name
            links[m.body(name).id] = UsdGeom.Xform.Define(s, parent).AddTransformOp()
            for _, body, v, f, c in model:
                if body != link:
                    continue
                masks = np.digitize(c[f].mean((1, 2)), [0.35, 0.64, 0.86])
                for k, color in enumerate((BLACK, (0.085, 0.094, 0.112), STEEL, LIGHT)):
                    sel = f[masks == k]
                    if not len(sel):
                        continue
                    ids, idx = np.unique(sel.ravel(), return_inverse=True)
                    bar.mesh(
                        v[ids],
                        idx.reshape(-1, 3),
                        color,
                        "steel" if k == 2 else "satin",
                        parent,
                        smooth=True,
                    )
        x, y, _ = BASE[i]
        bar.cylinder([x, y, -0.017], 0.111, 0.002, STEEL)
        for a in np.arange(8) * np.pi / 4:
            bar.cylinder(
                [x + 0.099 * np.cos(a), y + 0.099 * np.sin(a), -0.014],
                0.004,
                0.004,
                BLACK,
                "steel",
                n=6,
            )
        if i == 1 and dex and mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "tool_body1") < 0:
            continue
        parent = ["/World/SlicingKnife", "/World/Cradle"][i]
        tools.append(UsdGeom.Xform.Define(s, parent).AddTransformOp())
        if not dex:
            mount = -OFFSETS[i]
            bar.cylinder(
                mount - [0.0, 0.0, 0.052], 0.029, 0.104, STEEL, "steel", parent
            )
            bar.cylinder(
                mount - [0.0, 0.0, 0.020], 0.032, 0.030, BLACK, "rubber", parent
            )
            bar.cylinder(
                mount - [0.0, 0.0, 0.032], 0.0321, 0.005, AQUA, "vinyl", parent
            )
        if i == 0:
            bar.box([0.0, 0.139, 0.046], [0.026, 0.100, 0.024], BLACK, "rubber", parent)
            bar.box([0.0, 0.091, 0.046], [0.028, 0.006, 0.028], STEEL, "steel", parent)
            for z in (0.046,):
                for y in [0.102, 0.175]:
                    bar.cylinder(
                        [0.0, y, z], 0.003, 0.0266, LIGHT, "steel", parent, axis=0
                    )
            v, f = wedge()
            bevel = np.max(v[f, 2], axis=1) <= 0.0121
            for mask, color in [
                (bevel, (0.73, 0.763, 0.808)),
                (~bevel, (0.443, 0.480, 0.526)),
            ]:
                bar.mesh(v, f[mask], color, "blade", parent)
        else:
            bar.box([0.056, 0, 0.034], [0.134, 0.026, 0.016], STEEL, "steel", parent)
            bar.box([0.0, 0.0, 0.019], [0.016, 0.022, 0.018], STEEL, "steel", parent)
            for k, (p, h) in enumerate(PAD):
                bar.box(
                    p,
                    2 * np.array(h),
                    BLACK if k < 4 else STEEL,
                    "rubber" if k < 4 else "steel",
                    parent,
                )
            for xp in (0.0, 0.058):
                bar.cylinder(
                    [xp, 0.0, 0.043], 0.004, 0.002, BLACK, "steel", parent, n=6
                )
    return links, tools


def export(
    file,
    r,
    indices,
    view,
    aspect,
    *,
    optics=camera,
    counter=Counter,
    hardware=build,
    fields=surfaces,
    mesh_for=material_mesh,
):
    s = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    s.SetFramesPerSecond(FPS)
    s.SetTimeCodesPerSecond(FPS)
    s.SetStartTimeCode(0)
    s.SetEndTimeCode(len(indices) - 1)
    UsdGeom.Xform.Define(s, "/World")
    # Lime peeling supplies its own optics, materials and counter.
    slicing = optics is camera and counter is Counter
    if slicing and view == "hands":
        photograph(s, aspect, indices)
    else:
        optics(s, view, aspect, indices)
    look = FreshLimes(s, file) if slicing else Citrus(s, file)
    bar = JuiceCounter(look) if slicing else counter(look)
    bar.build()
    m, model, _ = hardware(float(r["dt"]), dex=r["q"].shape[1] > 14)
    links, tools = assembly(s, m, model, bar)
    d = mj.MjData(m)
    meshes = {}
    for i, (k, pieces) in enumerate(fields(r, indices)):
        # MuJoCo supplies a pre-integration tool frame for the last rigid step.
        coupled_pose(m, d, r["q"][k], r["v"][k])
        for j, op in links.items():
            op.Set(matrix(d.xmat[j].reshape(3, 3), d.xpos[j]), i)
        for j, op in enumerate(tools):
            k_site = m.site(f"tool{j}").id
            op.Set(matrix(d.site_xmat[k_site].reshape(3, 3), d.site_xpos[k_site]), i)
        for section in (False, True):
            x, faces, rest = mesh_for(pieces, section)
            if section not in meshes:
                path = "/World/Pulp" if section else "/World/Rind"
                meshes[section] = look.mesh(path, x, faces, rest, section)
            mesh = meshes[section]
            mesh.GetPointsAttr().Set(points(x), i)
            mesh.GetNormalsAttr().Set(points(normals(x, faces)), i)
            mesh.GetFaceVertexCountsAttr().Set(
                Vt.IntArray.FromNumpy(np.full(len(faces), 3, "i")), i
            )
            mesh.GetFaceVertexIndicesAttr().Set(
                Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(), "i")), i
            )
            st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
            uv = coordinates(rest, faces, section)
            if slicing and section:
                uv = whorl(uv, rest[:, 0])
            st.Set(
                Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")), i
            )
    s.GetRootLayer().Save()


def shoot(
    r,
    output,
    *,
    python,
    view="detail",
    frames=None,
    spp=12,
    width=1152,
    height=768,
    device="cuda:0",
    exporter=export,
):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(r["q"]))) if frames is None else frames
    source = output / (view + ".usdc")
    exporter(source, r, idx, view, width / height)
    # Other demos supply an exporter and keep the shared renderer defaults.
    options = {}
    if exporter is export:
        options = dict(
            environment=lighting(source),
            studio_lights=False,
            path_tracing_caches=False,
            texture_streaming=False,
        )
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
        **options,
    )
