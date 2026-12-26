"""FK of the saved joint angles and licensed scene dressing."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import trimesh
from pxr import Gf, Sdf, UsdGeom, UsdShade
from scipy.spatial.transform import Rotation

from litchisim.core.demo_registry import repository_root
from litchisim.engine.robot import sharpa_wave as sw
from litchisim.render.ovrtx.solids import Part, rounded_box

from .control import create


def robot(stage, mesh, joints, cfg):
    m, _ = create(hz=cfg["hz"], base=cfg["base"], grip=cfg["grip"])
    d = mj.MjData(m)
    x = ET.fromstring(
        '<mujoco><compiler angle="radian"/><asset/><worldbody/><contact/><actuator/></mujoco>'
    )
    _, am, hm, _ = sw.workcell(x, [(0.0, 0.0, 0.0)])
    parts = []
    for _, name, v, f, c in am:
        if not name.startswith("panda_link"):
            continue
        b = m.body("a0_" + name).id
        dark = c[f].mean(axis=(1, 2)) < 0.42
        if name in ("panda_link0", "panda_link7"):
            dark[:] = True
        for use in (dark, ~dark):
            if np.any(use):
                g = trimesh.Trimesh(v, f[use], process=False)
                g.remove_unreferenced_vertices()
                parts.append((b, g, "carbon" if use is dark else "white"))
    for name, file, p, q in hm:
        g = trimesh.load(file, force="mesh")
        g.vertices = Rotation.from_quat(q[[1, 2, 3, 0]]).apply(g.vertices) + p
        finish = (
            "pad"
            if "elastomer" in file.name
            else ("carbon" if name.endswith(("_VL", "_MP")) or "flange" in file.name else "white")
        )
        parts.append((m.body(name).id, g, finish))
    ops = {}
    for k, (b, g, color) in enumerate(parts):
        path = f"Franka/Part{b}"
        if b not in ops:
            t = UsdGeom.Xform.Define(stage, "/World/" + path)
            ops[b] = t.AddTransformOp()
        paint = {
            "carbon": (0.027, 0.036, 0.045),
            "white": (0.69, 0.735, 0.76),
            "pad": (0.063, 0.086, 0.099),
        }[color]
        mesh(
            path + f"/Panel{k}",
            Part(g.vertices, g.faces, g.vertex_normals, None),
            paint,
            0.59 if color == "pad" else 0.29,
            0.015 if color == "pad" else 0.13,
        )
    for j, s in enumerate(joints):
        d.qpos[:29] = s
        mj.mj_kinematics(m, d)
        for b, op in ops.items():
            mat = np.eye(4)
            mat[:3, :3] = d.xmat[b].reshape(3, 3).T
            mat[3, :3] = d.xpos[b]
            op.Set(Gf.Matrix4d(mat.tolist()), j)


def environment(stage, mesh):
    # Stationary set dressing is outside the swept robot and bottle workspace.

    def box(n, sz, loc, col, edge=0.003, metal=0.04, rough=0.4, tex=False):
        return mesh(n, rounded_box(sz, loc, edge, 3), col, rough, metal, tex=tex)

    oak = repository_root() / "data/runtime/measure_board/oak_albedo.jpg"
    box("Top", (2.44, 1.72, 0.054), (0.0, 0.0, -0.027), (0.4, 0.25, 0.16), 0.007, 0.02, 0.49, oak)
    box("Backdrop", (9.6, 0.06, 3.0), (0.0, 1.69, 0.96), (0.67, 0.674, 0.59), 0.007, 0.0, 0.83)
    box("Cabinet", (8.8, 0.38, 0.74), (0.0, 1.39, -0.231), (0.16, 0.285, 0.31), 0.01)
    box("BackRail", (8.8, 0.41, 0.023), (0.0, 1.39, 0.15), (0.47, 0.287, 0.15), 0.004)
    box("Panel", (1.02, 0.045, 2.36), (-1.056, 1.57, 0.73), (0.082, 0.053, 0.038), 0.005)
    for j in range(22):
        box(
            f"Lath{j}",
            (0.032, 0.029, 2.35),
            (-1.536 + j * 0.046, 1.539, 0.735),
            (0.423, 0.231, 0.113),
            0.003,
        )
    for i, x in enumerate([0.925, 1.51]):
        box(f"Seam{i}", (0.015, 0.021, 2.45), (x, 1.635, 0.798), (0.31, 0.308, 0.261))
    # Vertical luminous panels provide edge reflections in the transparent shell.
    for i, sgn in enumerate([-1.0, 1.0]):
        box(
            f"PanelLamp{i}",
            (0.18, 0.018, 1.6),
            (-0.125 + sgn * 1.45, -0.82, 0.77),
            (0.77, 0.78, 0.803),
        )
        shade = UsdShade.Shader.Get(stage, f"/World/Looks/PanelLamp{i}/Surface")
        shade.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(26.0, 28.0, 30.0))
