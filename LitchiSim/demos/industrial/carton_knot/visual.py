"""OVRTX replay driven exclusively by logged joint, rope and rigid body states."""

from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh as tm
from pxr import Gf, UsdGeom
from scipy.interpolate import CubicSpline

from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.workshop import (
    DARK,
    ROOT,
    STEEL,
    Workshop,
    matrix,
    tube,
    verts,
)

from .model import BASE, PLINTH, build
from .packing import bench, cardboard_stack
from .print_face import print_lid


def parcel(s):
    body = ROOT + "/Parcel"
    op = UsdGeom.Xform.Define(s.s, body).AddTransformOp()
    s.parent = body
    cardboard_stack(s)
    s.parent = body + "/Top"
    UsdGeom.Xform.Define(s.s, s.parent).AddTranslateOp().Set(
        Gf.Vec3d(0.0, 0.0, 0.05905)
    )
    print_lid(s, np.random.default_rng(144))
    s.parent = ROOT
    return op


def supports(s):
    s.parent = ROOT
    for x, y, _ in BASE:
        s.disk([x, y, PLINTH * 0.5], 0.081, PLINTH, STEEL)
        for z in [0.022, PLINTH - 0.016]:
            s.disk([x, y, z], 0.092, 0.025, DARK)
            s.disk([x, y, z + 0.009], 0.093, 0.003, STEEL)
        s.disk([x, y, 0.126], 0.082, 0.015, DARK)
    # Split the existing supports into a brushed pickup area and a ribbed pad.
    # Both finish at 25 mm, the same support height as in the dynamics.
    for j in (-1, 1):
        y = j * 0.3375
        s.bevel([0.0, y, 0.011], [0.756, 0.395, 0.022], 0.004, (0.19, 0.22, 0.24))
        s.bevel([0.1995, y, 0.0235], [0.357, 0.394, 0.003], 0.0012, (0.42, 0.48, 0.48))
        for ix in range(4):
            for iy in range(5):
                x = -0.3275 + ix * 0.099
                yy = j * (0.18 + iy * 0.07875)
                shade = 0.008 * ((ix + 2 * iy) % 3)
                s.bevel(
                    [x, yy, 0.0235],
                    [0.0978, 0.0774, 0.003],
                    0.0012,
                    (0.184 + shade, 0.226 + shade, 0.271 + shade),
                    "rubber",
                )
        for x in (-0.36, 0.36):
            for yy in (0.16, 0.515):
                s.disk([x, yy * j, 0.0248], 0.004, 0.001, DARK, n=8)


def braid(q):
    # Parallel-transport the braid around the measured axis. Two tracer
    # yarns and short dyed ends make relative sliding easy to see.
    t = np.linspace(0, 127, 127 * 6 + 1)
    a = CubicSpline(np.arange(128), q)(t)
    n = 16
    v, f = tube(a, 0.004, n)
    rings = v.reshape(-1, n, 3) - a[:, None]
    phi = np.arange(len(a)) * 2 * np.pi / 21
    offsets = np.arange(n)[None, :] * 2 * np.pi / n + phi[:, None]
    x, y = rings[:, 0], rings[:, n // 4]
    v = (
        a[:, None]
        + x[:, None] * np.cos(offsets)[:, :, None]
        + y[:, None] * np.sin(offsets)[:, :, None]
    )
    v = v.reshape(-1, 3)
    k = f[:, 0] // n
    tracer = f[:, 0] % 8 == 0
    material = np.where(tracer, 1, 0)
    material[k < 11] = 2
    material[k > len(a) - 13] = 1
    cap = np.arange(1, n - 1)
    ends = np.c_[np.zeros_like(cap), cap + 1, cap]
    return v, [
        f[material == 0],
        np.vstack([f[material == 1], len(v) - 1 - ends]),
        np.vstack([f[material == 2], ends]),
    ]


class Workcell(Workshop):
    def bevel(self, p, size, r, c, finish="metal"):
        unit = tm.creation.icosphere(subdivisions=2, radius=r).vertices
        offset = tm.creation.box(extents=np.array(size) - 2 * r).vertices
        part = tm.convex.convex_hull((unit[:, None] + offset).reshape(-1, 3))
        self.mesh(part.vertices + p, part.faces, c, finish, smooth=True)

    def export(self, r, idx, view, ratio):
        m, (model, art), _ = build()
        d = mj.MjData(m)
        self.pair(m, model, art, BASE)
        bench(self)
        supports(self)
        op = parcel(self)
        self.camera(idx, view, ratio)
        self.flush()
        dye = [(0.965, 0.886, 0.674), (0.017, 0.104, 0.151), (0.769, 0.098, 0.017)]
        if view == "ego":
            # Unbleached braid with a single woven tracer and dipped tail.
            dye = [(0.96, 0.94, 0.90), (0.62, 0.64, 0.60), (0.60, 0.19, 0.10)]
        for frame, k in enumerate(idx):
            d.qpos[:] = r["q"][k]
            mj.mj_kinematics(m, d)
            for link, pose in self.links.items():
                pose.Set(matrix(d.xmat[link], d.xpos[link]), frame)
            b = r["box"][k]
            basis = b[3:12].reshape(3, 3).T
            op.Set(
                matrix(
                    basis
                    @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
                    b[:3],
                ),
                frame,
            )
            v, faces = braid(r["rope"][k])
            if frame == 0:
                meshes = [
                    self.geo(None, f, c, "rubber", ROOT).GetPointsAttr()
                    for f, c in zip(faces, dye, strict=True)
                ]
            pts = verts(v)
            for mesh in meshes:
                mesh.Set(pts, frame)
        self.s.GetRootLayer().Save()

    def camera(self, idx, view, ratio):
        if view == "ego":
            return ego_camera(self.s, __file__, ratio, idx)
        cam = UsdGeom.Camera.Define(self.s, "/World/ReleaseCamera")
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.002, 30.0))
        cam.CreateHorizontalApertureAttr(24.0 * ratio)
        cam.CreateVerticalApertureAttr(24.0)
        cam.CreateFocalLengthAttr(12.0 / np.tan(np.radians(33.0) / 2))
        op = cam.AddTransformOp()
        for j, i in enumerate(idx):
            t = (i + 1) / 25.0
            eye, at = (0.20, -2.32, 1.62), (0.0, 0.0, 0.438)
            up = (0.0, 0.0, 1.0)
            if view == "top":
                eye, at = (0.032, -0.367, 1.635), (0.0, 0.0, 0.24)
            if view == "service":
                # Align the long edge with the E144 overhead view. Cut at
                # the pause after tightening so both loaded ends stay visible.
                if t < 19.84:
                    eye, at = (-0.36, -0.41, 1.72), (-0.008, 0.006, 0.165)
                    up = (-1.0, -0.22, 0.0)
                    focal = 63.0
                else:
                    eye, at = (-0.48, -1.50, 0.874), (0.0, 0.0, 0.375)
                    focal = 37.0
                cam.GetFocalLengthAttr().Set(focal * min(1.0, 0.75 * ratio), j)
            if view == "knot":
                eye, at = (-0.038, -0.644, 0.608), (0.013, 0.0, 0.246)
                if t > 17.77:
                    eye, at = (-0.019, -0.408, 0.392), (0.024, 0.0, 0.197)
                if t > 20.34:
                    eye, at = (-0.046, -1.625, 0.748), (0.0, 0.0, 0.409)
                if t > 24.12:
                    eye, at = (-0.084, -0.585, 0.777), (0.0, 0.0, 0.636)
            op.Set(
                Gf.Matrix4d()
                .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*at), Gf.Vec3d(*up))
                .GetInverse(),
                j,
            )


def shoot(
    r,
    output,
    view="service",
    width=1152,
    height=768,
    spp=12,
    python=None,
    device="cuda:0",
    frames=None,
):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # The reference ends on the tightened knot. Keep the lift in the
    # recording for verification and in the other playback views.
    count = len(r["q"])
    if view == "ego":
        count = min(count, 495)
    idx = list(range(count)) if frames is None else frames
    path = output / (view + ".usdc")
    Workcell(path, len(idx)).export(r, idx, view, width / height)
    return render_usd(
        path,
        output / view,
        start=0,
        end=len(idx) - 1,
        fps=25,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        max_bounces=5,
        python=Path(python) if python else None,
        device=device,
        write_png=frames is not None,
    )
