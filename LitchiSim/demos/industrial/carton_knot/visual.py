"""OVRTX replay driven exclusively by logged joint, rope and rigid body states."""

from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh as tm
from pxr import Gf, UsdGeom, UsdShade
from scipy.interpolate import CubicSpline

from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.hand_pair import GRAPHITE, IVORY, TITANIUM
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.workshop import (
    DARK,
    ROOT,
    STEEL,
    WHITE,
    Workshop,
    matrix,
    tube,
    verts,
)

from .dispatch import dispatch_rack, lighting
from .model import BASE, PLINTH, build
from .packing import bench, cardboard_stack
from .print_face import print_lid
from .surfaces import TILES, project, stock_maps, texture, weave, yarn_maps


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


RINGS = np.linspace(0, 127, 127 * 6 + 1)


def yarn_directions(rope):
    # Twist is not recorded. Parallel transport through time gives a no-spin
    # material reference at each centreline sample, independent of shot cuts.
    centres = CubicSpline(np.arange(128), rope, axis=1)(RINGS)
    tangent = np.gradient(centres, axis=1)
    tangent /= np.linalg.norm(tangent, axis=2, keepdims=True)
    axis = np.empty_like(tangent)
    axis[0] = tube(centres[0], 1.0, 4)[0][::4] - centres[0]
    for k in range(1, len(tangent)):
        bisector = tangent[k - 1] + tangent[k]
        bisector /= np.linalg.norm(bisector, axis=1, keepdims=True)
        along = (bisector * axis[k - 1]).sum(1, keepdims=True)
        axis[k] = axis[k - 1] - 2 * along * bisector
    return axis


def braid(q):
    # Keep the original tube, end caps and three face groups. The dye
    # pattern is now sampled using the transported material direction.
    a = CubicSpline(np.arange(128), q)(RINGS)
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


def _ease(frame, start, end):
    t = np.clip((frame - start) / (end - start), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class Workcell(Workshop):
    def geo(self, v, f, color, finish, parent, smooth=False):
        # Preserve the shared hand/arm meshes and link-local coordinates.
        if parent.endswith(("panda_link5", "panda_link6")) and color != STEEL:
            # Unmarked enamel on the two wrist covers.
            color = WHITE
        if color in (WHITE, IVORY):
            color, finish = (0.64, 0.637, 0.61), "shell"
        elif color == GRAPHITE:
            color, finish = (0.054, 0.062, 0.075), "grip"
        elif color in (STEEL, TITANIUM) or color == (0.42, 0.48, 0.48):
            finish = "steel"
        mesh = super().geo(v, f, color, finish, parent, smooth)
        if finish == "roll":
            # Tape strips run round the core before stepping outwards.
            mesh.CreateOrientationAttr(UsdGeom.Tokens.leftHanded)
        if finish in TILES or finish == "label":
            project(mesh, v, f, finish)
        return mesh

    def coat(self, color, finish):
        if (color, finish) in self.palette:
            return self.palette[color, finish]
        mat = super().coat(color, finish)
        shader = UsdShade.Shader.Get(self.s, mat.GetPath().AppendChild("surface"))
        if finish in TILES:
            maps = {"normal": finish + "N", "roughness": finish + "R"}
            if finish in ("deck", "liner"):
                maps["diffuseColor"] = finish
            if finish == "steel":
                shader.GetInput("metallic").Set(0.86)
            texture(shader, self.folder, maps)
        elif finish == "label":
            texture(shader, self.folder, {"diffuseColor": "label"})
        elif finish == "yarn":
            shader.GetInput("roughness").Set(0.61)
            texture(shader, self.yarn_folder, {"diffuseColor": "yarn", "normal": "twist"})
        elif finish == "roll":
            shader.GetInput("roughness").Set(0.23)
        return mat

    def bevel(self, p, size, r, c, finish="metal"):
        unit = tm.creation.icosphere(subdivisions=2, radius=r).vertices
        offset = tm.creation.box(extents=np.array(size) - 2 * r).vertices
        part = tm.convex.convex_hull((unit[:, None] + offset).reshape(-1, 3))
        # Averaging the bevel normals across the broad worktop offsets
        # secondary rays by more than the height of a tape roll.
        self.mesh(part.vertices + p, part.faces, c, finish, smooth=finish != "deck")

    def export(self, r, idx, view, ratio):
        m, (model, art), _ = build()
        d = mj.MjData(m)
        self.pair(m, model, art, BASE)
        bench(self)
        dispatch_rack(self)
        supports(self)
        op = parcel(self)
        self.folder = Path(self.s.GetRootLayer().realPath).parent / "carton_textures"
        stock_maps(self.folder)
        self.camera(idx, view, ratio)
        self.flush()
        dye = [(0.011, 0.214, 0.313), (0.093, 0.419, 0.463), (0.79, 0.074, 0.018)]
        if view == "ego":
            # Unbleached braid with a single woven tracer and dipped tail.
            dye = [(0.96, 0.94, 0.90), (0.62, 0.64, 0.60), (0.60, 0.19, 0.10)]
        # Different cameras can be exported side by side with different dyes.
        self.yarn_folder = self.folder.with_name(f"carton_yarn_{view}")
        self.yarn_folder.mkdir(exist_ok=True)
        yarn_maps(self.yarn_folder, dye)
        reference = yarn_directions(r["rope"])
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
                meshes = []
                for f, color in zip(faces, dye, strict=True):
                    mesh = self.geo(None, f, color, "yarn", ROOT)
                    meshes.append((mesh, weave(mesh, f)))
            pts = verts(v)
            rings = v.reshape(-1, 16, 3)
            radial = (rings - rings.mean(1, keepdims=True)) / 0.004
            normals = verts(radial.reshape(-1, 3))
            angle = np.arctan2(
                (radial[:, 4] * reference[k]).sum(1),
                (radial[:, 0] * reference[k]).sum(1),
            )
            phase = np.unwrap(angle) / (2 * np.pi)
            for mesh, set_phase in meshes:
                mesh.GetPointsAttr().Set(pts, frame)
                mesh.GetNormalsAttr().Set(normals, frame)
                set_phase(phase, frame)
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
                # Release, first crossing, return, tightening and proof of lift.
                if i < 90:
                    eye, at = (-0.295, -1.28, 0.951), (0, 0, 0.24)
                    focal = 41.5
                elif i < 220:
                    # Follow the fingertips above the loop on both pulls.
                    height = 0.216 + 0.095 * _ease(i, 178, 204)
                    eye, at = (-0.24, 0.78, 0.881), (-0.021, 0.023, height)
                    focal = 60.0
                elif i < 336:
                    eye, at = (0.34, 0.812, 0.893), (-0.01, 0.016, 0.219)
                    focal = 57.0
                elif i < 393:
                    # See the pinching pads and the dipped end from the side.
                    eye, at = (0.433, -0.055, 0.433), (0.012, 0.07, 0.239)
                    focal = 33.5
                elif i < 439:
                    height = 0.242 + 0.082 * _ease(i, 399, 421)
                    eye, at = (0.135, 0.67, 0.715), (0.007, 0.005, height)
                    focal = 60.0
                elif i < 515:
                    height = 0.19 + 0.047 * (1 - _ease(i, 439, 470))
                    eye, at = (0.08, -0.81, 0.862), (-0.013, -0.01, height)
                    focal = 62.0
                elif i < 595:
                    height = 0.231 + 0.222 * _ease(i, 552, 595)
                    eye, at = (-0.24, -1.46, 0.72), (0.0, 0.0, height)
                    focal = 40.0
                else:
                    eye, at = (-0.074, -1.38, 0.644), (0.012, 0.0, 0.478)
                    focal = 51.0
                cam.GetFocalLengthAttr().Set(focal * min(1.0, 0.75 * ratio), j)
                direction = np.subtract(eye, at)
                focus, stop = (0.01, 0.015, 0.17), 8.2
                if i < 90 or 515 <= i < 595:
                    focus, stop = at, 3.1
                elif 336 <= i < 393:
                    focus, stop = (0.047, 0.035, 0.17), 11.0
                elif i >= 595:
                    focus, stop = (0.02, -0.145, 0.443), 6.2
                # USD lens units are tenths of a metre.
                distance = np.dot(np.subtract(eye, focus), direction)
                cam.CreateFStopAttr().Set(100 * stop, j)
                cam.CreateFocusDistanceAttr().Set(
                    float(distance / np.linalg.norm(direction)), j
                )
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
    return _render(
        path, output / view, 0, len(idx) - 1, width, height, spp, python, device,
        write_png=frames is not None,
    )


def _render(path, output, start, end, width, height, spp, python, device, *, write_png):
    """Render an inclusive range of a single evaluated replay stage."""
    return render_usd(
        path,
        output,
        start=start,
        end=end,
        fps=25,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        temporal_denoise=False,
        path_tracing_caches=False,
        texture_streaming=False,
        environment=lighting(path.parent / "dispatch.usda"),
        studio_lights=False,
        max_bounces=5,
        python=Path(python) if python else None,
        device=device,
        write_png=write_png,
    )
