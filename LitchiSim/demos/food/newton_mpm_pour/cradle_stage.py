"""OVRTX presentation of captured liquid transfer and free-cup manipulation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np
import trimesh
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import _pantry
from .cradle_surface import water_surface
from .ovrtx_contract import split_service, validate_glass_exterior
from .scene import _load_glass_visual


def _vec(rgb):
    return Gf.Vec3f(*map(float, rgb))


def _material(
    stage, name, color, rough=0.32, metal=0.0, opacity=1.0, emit=0.0, vertex=False
):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    tint = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    tint.Set(_vec(color))
    if vertex:
        read = UsdShade.Shader.Define(stage, path + "/Tint")
        read.CreateIdAttr("UsdPrimvarReader_float3")
        read.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
        tint.ConnectToSource(read.ConnectableAPI(), "result")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if emit:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            _vec(np.multiply(color, emit))
        )
    if opacity < 1.0:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(
            1.5 if name == "Glass" else 1.333
        )
    if rough < 0.25:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.6)
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.05)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    if name in ("Glass", "Water"):
        from litchisim.render.ovrtx.usd import set_mdl_surface

        liquid = name == "Water"
        set_mdl_surface(
            mat,
            path + "/MDL",
            "OmniGlass.mdl",
            "OmniGlass",
            {
                "glass_color": [0.725, 0.937, 0.996]
                if liquid and not vertex
                else [1.0, 1.0, 1.0],
                "reflection_color": [1.0, 1.0, 1.0],
                "thin_walled": False,
                "depth": (0.083 if vertex else 0.088) if liquid else 0.0,
                "enable_opacity": False,
                "cutout_opacity": 1.0,
                "glass_ior": 1.333 if liquid else 1.5,
                "frosting_roughness": 0.008 if liquid else 0.015,
            },
        )
    return mat


def _geometry(mesh, v, f, n, t=None):
    if t is None:
        t = Usd.TimeCode.Default()
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(v, np.float32)), t)
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(n, np.float32)), t)
    mesh.GetFaceVertexCountsAttr().Set(
        Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)), t
    )
    mesh.GetFaceVertexIndicesAttr().Set(
        Vt.IntArray.FromNumpy(np.ravel(f).astype(np.int32)), t
    )
    mesh.GetExtentAttr().Set(
        Vt.Vec3fArray.FromNumpy(np.array([v.min(0), v.max(0)], np.float32)), t
    )


def _mesh(stage, path, mat, geometry=None):
    obj = UsdGeom.Mesh.Define(stage, path)
    obj.CreateSubdivisionSchemeAttr("none")
    obj.CreateDoubleSidedAttr(True)
    obj.SetNormalsInterpolation("vertex")
    UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat)
    if geometry is not None:
        _geometry(obj, *geometry)
    return obj


def _transform(stage, path):
    obj = UsdGeom.Xform.Define(stage, path)
    move = obj.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    rot = obj.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)

    def set_pose(pose, t=None):
        if t is None:
            t = Usd.TimeCode.Default()
        move.Set(Gf.Vec3d(*map(float, pose[:3])), t)
        quat = np.asarray(pose[3:], dtype=float)
        quat /= np.linalg.norm(quat)
        rot.Set(Gf.Quatd(float(quat[3]), Gf.Vec3d(*quat[:3].tolist())), t)

    return set_pose


def _camera(stage, eye, target, span, times=None):
    camera = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
    direction = np.subtract(target, eye)
    depth = np.linalg.norm(direction)
    direction /= depth
    side = np.cross(direction, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    quat = Rotation.from_matrix(
        np.column_stack([side, np.cross(side, direction), -direction])
    ).as_quat()
    camera.AddTranslateOp().Set(Gf.Vec3d(*eye.tolist()))
    camera.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(quat[3], Gf.Vec3d(*quat[:3].tolist()))
    )
    camera.CreateHorizontalApertureAttr(24.0)
    camera.CreateVerticalApertureAttr(13.5)
    focal = camera.CreateFocalLengthAttr(13.5 * depth / span)
    if times is not None:
        orient = camera.GetOrderedXformOps()[1]
        for i, t in enumerate(times):
            u = np.clip((t - (4.16 if span > 0.45 else 3.35)) / 1.6, 0.0, 1.0)
            u = u * u * (3.0 - 2.0 * u)
            look = (1.0 - u) * target + u * np.array(
                [0.335, -0.10, 0.097 if span > 0.45 else 0.049]
            )
            delta = look - eye
            delta /= np.linalg.norm(delta)
            right = np.cross(delta, [0.0, 0.0, 1.0])
            right /= np.linalg.norm(right)
            q = Rotation.from_matrix(
                np.column_stack([right, np.cross(right, delta), -delta])
            ).as_quat()
            orient.Set(Gf.Quatd(q[3], Gf.Vec3d(*q[:3].tolist())), i)
            focal.Set(13.5 * depth / (span - u * (0.110 if span > 0.45 else 0.136)), i)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 20.0))


def _box(size, r):
    """Rounded horizontal corners and a narrow machined edge bevel."""
    w, d, h = np.array(size) / 2.0
    if r <= 0:
        part = trimesh.creation.box(extents=size)
        part.unmerge_vertices()
        return part
    b = min(r * 0.38, h * 0.48, 0.00175)
    levels = [(b, -h), (0, -h + b), (0, h - b), (b, h)]
    vertices = []
    for inset, z in levels:
        for i, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for angle in np.linspace(i, i + 1, 9) * np.pi / 2:
                vertices.append(
                    [
                        x * (w - r) + (r - inset) * np.cos(angle),
                        y * (d - r) + (r - inset) * np.sin(angle),
                        z,
                    ]
                )
    faces = []
    n = len(vertices) // len(levels)
    for k in range(len(levels) - 1):
        for i in range(n):
            a = k * n + i
            c = k * n + (i + 1) % n
            faces.extend([(a, c, c + n), (a, c + n, a + n)])
    m = (len(levels) - 1) * n
    for i in range(1, n - 1):
        faces.extend([(0, i + 1, i), (m, m + i, m + i + 1)])
    return trimesh.Trimesh(vertices, faces, process=False)


def _lathe(profile):
    return trimesh.creation.revolve(np.array(profile), sections=72)


def _ring(r, h, w):
    return _lathe(
        [(r - w, -h / 2), (r, -h / 2), (r, h / 2), (r - w, h / 2), (r - w, -h / 2)]
    )


class ArmView:
    """Bind the MuJoCo fixture's actual visible meshes to the recorded joint states."""

    def __init__(self, stage, cfg):
        from litchisim.engine.mujoco_fixture import fixture_setup

        from .cup_hand import Glass

        self.stage = stage
        self.station = Glass(cfg)
        self.parts = []
        self.materials = {}
        fixture_setup(cfg, self.station).register(self)

    def add_mesh(self, name, vertices, faces, *, color, **kw):
        i = self.station.model.geom(name).id
        path = f"/World/Manipulator/Link{i}"
        pose = _transform(self.stage, path)
        self.parts.append((i, pose))
        shade = tuple(color)
        rough = 0.32
        metal = 0.18
        if name.endswith("_skin"):
            if "tip_sensor" in name:
                shade = (0.038, 0.15, 0.20)
            elif "proximal_abd" in name:
                shade = (0.1, 0.14, 0.17)
            else:
                shade = (0.72, 0.78, 0.81)
        if name in self.station.grip_parts:
            rough = 0.44 if name == "grip" else 0.27
        if split_service(self.station.cfg):
            metal = 0.03
            rough = 0.34
            if "tip_sensor" in name:
                shade, rough = (0.022, 0.073, 0.086), 0.61
            elif name.endswith("_skin") and "abd" not in name:
                shade, rough = (0.72, 0.72, 0.68), 0.38
            elif name.endswith("_coupler"):
                shade, rough, metal = (0.083, 0.194, 0.209), 0.29, 0.69
        if shade not in self.materials:
            self.materials[shade] = _material(
                self.stage, "ArmFinish" + str(i), shade, rough, metal
            )
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        if name in self.station.grip_parts:
            # Keep each part inside the physical contact box and round the
            # four edges of the molded grip and its overhanging cap.
            fillet = {"grip": 0.0095, "heel": 0.0112, "stem": 0.003, "root": 0.0045}
            mesh = _box(self.station.model.geom_size[i] * 2.0, fillet[name])
        visual = _mesh(
            self.stage,
            path + "/Visual",
            self.materials[shade],
            (mesh.vertices, mesh.faces, mesh.vertex_normals),
        )

        if split_service(self.station.cfg) and min(shade) > 0.5:
            _pantry.shell(self.stage, self.materials[shade], visual, mesh)

    def set(self, q, i):
        import mujoco

        m, d = self.station.model, self.station.data
        d.qpos[:] = q[: m.nq]
        mujoco.mj_kinematics(m, d)
        quats = Rotation.from_matrix(d.geom_xmat.reshape(-1, 3, 3)).as_quat()
        for geom, pose in self.parts:
            pose(np.r_[d.geom_xpos[geom], quats[geom]], i)


def _glass_view(t, offset):
    """Keep the fingers clear of both foreground rims as the source leaves the bench."""

    def move(start, duration):
        u = np.clip((t - start) / duration, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    lift = move(1.05, 0.93) - move(12.90, 1.0)
    if t < 1.77 or 13.2 <= t < 14.9:
        look = np.array([0.237, -0.096, 0.095]) + lift * np.array([0.0, -0.049, 0.148])
        return np.array([0.554, -0.691, 0.64]), look, 0.265 + 0.058 * lift
    if t < 2.97 or t >= 14.90:
        return np.array([0.642, -1.201, 0.685]), np.array([0.222, -0.065, 0.297]), 0.94
    pan = move(5.62, 1.45) - move(11.13, 1.56)
    shift = np.r_[offset, 0.0] * pan
    wide = move(5.18, 0.58) - move(6.69, 0.82) + move(10.91, 0.72)
    look = np.array([0.266, -0.210, 0.162]) + 0.92 * shift
    look += wide * np.array([-0.031, 0.014, 0.034])
    eye = np.array([0.46, -1.053, 0.411]) + 0.62 * shift
    return eye, look, 0.386 + 0.119 * wide


def _arm_camera(stage, cfg, times):
    if split_service(cfg):
        return _pantry.camera(stage, times)

    def smooth(t, duration):
        u = np.clip(t / duration, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    lab = "stirrer" in cfg
    eye = np.array([-0.265, -1.06, 0.49]) if lab else np.array([0.429, -1.06, 0.475])
    mid = np.array([0.296, -0.098, 0.155]) if lab else np.array([0.276, -0.118, 0.148])
    _camera(stage, eye, mid, 0.49)
    cam = UsdGeom.Camera.Get(stage, "/World/ReleaseCamera")
    move, orient = cam.GetOrderedXformOps()
    for i, t in enumerate(times):
        if cfg["motion"]["hand"].get("grasp") == "body":
            pos, look, span = _glass_view(t, cfg["motion"]["hand"]["shift"])
        else:
            wide = 1.0 - smooth(t - 0.24, 1.68)
            shift = 0.0
            close = 0.0
            if lab:
                close = smooth(t - 6.45, 2.88)
            else:
                shift = smooth(t - 5.62, 1.63) - smooth(t - 11.13, 1.87)
                wide += smooth(t - 13.91, 1.55)
            look = mid.copy()
            span = 0.52 if lab else 0.505
            if not lab:
                look += np.r_[cfg["motion"]["hand"]["shift"], 0.0] * shift * 0.82
            else:
                look += close * (np.array([0.341, -0.106, 0.055]) - mid)
                span -= close * 0.228
            look += wide * (
                np.array([0.112, 0.003, 0.302] if lab else [0.08, -0.01, 0.302]) - look
            )
            span += wide * (0.404 if lab else 0.461)
            pos = (
                eye
                + wide * np.array([0.08, -0.04, 0.132])
                + close * np.array([0.491, 0.0, -0.203])
            )
            if not lab:
                pos += np.array([-0.345, 0.0, 0.033]) * (
                    smooth(t - 1.65, 1.46) - smooth(t - 11.3, 2.05)
                )
                pos += wide * np.array([-0.466, 0.0, -0.012])
        delta = look - pos
        depth = np.linalg.norm(delta)
        delta /= depth
        right = np.cross(delta, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        quat = Rotation.from_matrix(
            np.column_stack([right, np.cross(right, delta), -delta])
        ).as_quat()
        move.Set(Gf.Vec3d(*map(float, pos)), i)
        orient.Set(Gf.Quatd(float(quat[3]), Gf.Vec3d(*map(float, quat[:3]))), i)
        cam.GetFocalLengthAttr().Set(13.5 * depth / span, i)


class Station:
    """Rigid visual fittings keyed to the exact poses of the fluid colliders."""

    def __init__(self, stage, cfg):
        self.stage = stage
        self.cfg = cfg
        self.lab = "thermal" in cfg.get("sensors", {})
        self.count = 0
        self.axle = cfg["motion"]["cradle"]
        self.origin = np.array(cfg["motion"]["offset_zup"])
        self.materials = {}
        self._palette()
        self.root = "/World/Station"
        _transform(stage, self.root)(np.r_[self.origin, 0, 0, 0, 1])
        self.fixed = self.root
        self.hand = "hand" in cfg["motion"]
        if self.hand:
            self.arm_station()
        else:
            self.motor()
        if "stirrer" in cfg:
            self.mixer()
        self.bench()
        self.shaft = "/World/Source"
        self.dest = "/World/Receiver"
        self.source_pose = _transform(stage, self.shaft)
        self.receiver_pose = _transform(stage, self.dest)
        glass = _load_glass_visual(cfg["cups"]["visual"]["asset"])
        if cfg["motion"].get("hand", {}).get("grasp") != "body":
            self.grip()
        targets = [self.shaft, self.dest]
        if not self.lab:
            _transform(stage, "/World/Second")(np.r_[cfg["cups"]["second"], 0, 0, 0, 1])
            targets.append("/World/Second")
        for path in targets:
            _mesh(stage, path + "/Glass", self.materials["Glass"], glass)
            self.details(path, path == self.shaft)
        if self.lab:
            self.display()

    def _palette(self):
        def add(name, *args, **kwargs):
            self.materials[name] = _material(self.stage, name, *args, **kwargs)

        add("Glass", (0.78, 0.90, 0.94), 0.08, 0.0, 0.115)
        add("Steel", (0.48, 0.56, 0.62), 0.24, 0.86)
        add("Black", (0.009, 0.016, 0.022), 0.42, 0.04)
        add("Rubber", (0.035, 0.040, 0.041), 0.62)
        add(
            "Chassis",
            (0.78, 0.83, 0.85) if self.lab else (0.025, 0.135, 0.139),
            0.26,
            0.14,
        )
        add(
            "Trim",
            (0.015, 0.27, 0.48) if self.lab else (0.56, 0.255, 0.082),
            0.23,
            0.54,
        )
        add(
            "Enamel",
            (0.025, 0.067, 0.133) if self.lab else (0.82, 0.73, 0.54),
            0.25,
            0.2,
        )
        add("Wall", (0.34, 0.46, 0.53) if self.lab else (0.5, 0.60, 0.57), 0.68)
        add("Table", (0.56, 0.59, 0.61) if self.lab else (0.38, 0.252, 0.145), 0.5)
        add("Back", (0.53, 0.61, 0.65) if self.lab else (0.20, 0.317, 0.305), 0.55)
        add("Gauge", (0.054, 0.084, 0.11) if self.lab else (0.7, 0.77, 0.74), 0.35)
        add("LED", (0.18, 0.83, 1.0), 0.27, emit=2.0)
        add("Warm", (1.0, 0.27, 0.04), 0.27, emit=1.0)
        add("Ink", (0.014, 0.019, 0.023), 0.37)
        add(
            "Water",
            (0.017, 0.325, 0.51),
            0.13,
            0.0,
            0.88 if not self.lab else 0.98,
            vertex=self.lab,
        )

    def put(self, part, pos, mat, rotate=None, root=None):
        if rotate is not None:
            part.apply_transform(
                trimesh.transformations.rotation_matrix(rotate[0], rotate[1])
            )
        part.apply_translation(pos)
        self.count += 1
        return _mesh(
            self.stage,
            f"{root or self.fixed}/Part_{self.count}",
            self.materials[mat],
            (part.vertices, part.faces, part.vertex_normals),
        )

    def box(self, pos, size, mat, r=0.0, root=None):
        return self.put(_box(size, r), pos, mat, root=root)

    def cylinder(self, pos, radius, height, mat, y=False, root=None):
        mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=64)
        return self.put(
            mesh, pos, mat, (math.pi / 2, [1, 0, 0]) if y else None, root=root
        )

    def arm_station(self):
        hand = self.cfg["motion"]["hand"]
        cx = 0.049 if self.lab else 0.015
        width = 0.337 if self.lab else 0.391
        depth = 0.19 if self.lab else 0.298
        cy = 0.0 if self.lab else -0.027
        self.box((cx, cy, -0.027), (width, depth, 0.046), "Chassis", 0.015)
        self.box(
            (cx, cy, -0.005), (width + 0.002, depth + 0.002, 0.007), "Steel", 0.016
        )
        deck = self.box(
            (cx, cy, -0.001),
            (width, depth, 0.002),
            "Enamel" if self.lab else "Steel",
            0.016,
        )
        if split_service(self.cfg):
            _pantry.satin(self.stage, deck)
        self.box((cx, cy, -0.048), (width - 0.006, depth - 0.007, 0.004), "Trim", 0.013)
        for a in (-1, 1):
            for b in (-1, 1):
                self.cylinder(
                    (
                        cx + a * (width / 2 - 0.035),
                        cy + b * (depth / 2 - 0.030),
                        -0.054,
                    ),
                    0.016,
                    0.009,
                    "Rubber",
                )
                self.cylinder(
                    (
                        cx + a * (width / 2 - 0.017),
                        cy + b * (depth / 2 - 0.017),
                        0.00025,
                    ),
                    0.0031,
                    0.0006,
                    "Trim",
                )
        bx, by, _ = np.subtract(hand["base"], self.origin)
        self.cylinder((bx, by, -0.031), 0.10, 0.055, "Steel")
        self.cylinder((bx, by, -0.003), 0.097, 0.006, "Chassis")
        if not self.lab:
            for x in np.linspace(-0.05, 0.05, 21):
                self.box(
                    (x, cy - depth / 2 - 0.0005, -0.026),
                    (0.002, 0.001, 0.019),
                    "Black",
                    0.0004,
                )
            for x in (-0.137, 0.137):
                self.cylinder(
                    (x, cy - depth / 2 - 0.001, -0.026), 0.013, 0.005, "Rubber", y=True
                )
                self.cylinder(
                    (x, cy - depth / 2 - 0.005, -0.026), 0.010, 0.006, "Trim", y=True
                )

    def motor(self):
        z = self.axle["shaft_height"]
        cx = 0.049 if self.lab else 0
        w = 0.337 if self.lab else 0.391
        self.box((cx, 0, -0.027), (w, 0.19, 0.046), "Chassis", 0.018)
        self.box((cx, 0, -0.005), (w + 0.002, 0.192, 0.007), "Steel", 0.018)
        self.box(
            (cx, 0, -0.001), (w, 0.19, 0.002), "Enamel" if self.lab else "Steel", 0.016
        )
        self.box((cx, 0, -0.048), (w - 0.006, 0.183, 0.004), "Trim", 0.014)
        for u in (-1, 1):
            for v in (-1, 1):
                self.cylinder(
                    (cx + u * (w / 2 - 0.035), v * 0.062, -0.054),
                    0.016,
                    0.009,
                    "Rubber",
                )
                self.cylinder(
                    (cx + u * (w / 2 - 0.017), v * 0.078, 0.00025),
                    0.0031,
                    0.0006,
                    "Trim",
                )
                self.box(
                    (cx + u * (w / 2 - 0.017), v * 0.078, 0.0006),
                    (0.003, 0.0007, 0.0003),
                    "Black",
                )
        self.box((0, 0.068, z / 2), (0.076, 0.049, z), "Chassis", 0.009)
        self.box((0, 0.068, 0.009), (0.091, 0.053, 0.018), "Trim", 0.006)
        self.box((0, 0.068, 0.017), (0.086, 0.052, 0.006), "Chassis", 0.006)
        for x in (-0.028, 0.028):
            self.box((x, 0.0435, 0.088), (0.003, 0.003, 0.127), "Steel", 0.001)
        for x in np.linspace(-0.016, 0.016, 6):
            self.box((x, 0.043, 0.050), (0.0028, 0.001, 0.031), "Black", 0.0004)
        self.box((0, 0.043, 0.127), (0.039, 0.003, 0.012), "Black", 0.001)
        for x in (-0.011, 0.0, 0.011):
            self.cylinder(
                (x, 0.041, 0.127), 0.0023, 0.0013, "LED" if x == 0 else "Trim", y=True
            )
        self.cylinder((0, 0.071, z), 0.046, 0.051, "Chassis", y=True)
        self.cylinder((0, 0.047, z), 0.042, 0.005, "Trim", y=True)
        self.cylinder((0, 0.045, z), 0.031, 0.005, "Steel", y=True)
        self.cylinder((0, 0.043, z), 0.022, 0.004, "Black", y=True)
        if not self.lab:
            for x in np.arange(-0.043, 0.045, 0.005):
                self.box((x, -0.0955, -0.027), (0.002, 0.001, 0.019), "Black", 0.0004)
            for x in (-0.137, 0.137):
                self.cylinder((x, -0.096, -0.026), 0.013, 0.005, "Rubber", y=True)
                self.cylinder((x, -0.100, -0.026), 0.01, 0.006, "Trim", y=True)
                self.box((x, -0.1032, -0.020), (0.0015, 0.0005, 0.006), "Enamel")

    def grip(self):
        if self.hand:
            z = self.cfg["motion"]["hand"].get("height", 0.087) - 0.039
            r = 0.02654 + z * 0.095 + 0.001
            self.put(_ring(r, 0.011, 0.0017), (0, 0, z), "Trim", root=self.shaft)
            self.put(
                _ring(r + 0.0004, 0.0016, 0.0018),
                (0, 0, z + 0.0044),
                "Steel",
                root=self.shaft,
            )
            self.box(
                (0, 0.0325, z), (0.026, 0.008, 0.0115), "Trim", 0.002, root=self.shaft
            )
            for x in (-0.009, 0.009):
                self.cylinder(
                    (x, 0.0365, z), 0.0018, 0.001, "Steel", y=True, root=self.shaft
                )
            return
        h = self.axle["grip_height"]
        self.cylinder((0, 0.039, h), 0.012, 0.012, "Steel", y=True, root=self.shaft)
        self.put(_ring(0.0342, 0.017, 0.003), (0, 0, h), "Rubber", root=self.shaft)
        self.box((0, 0.034, h), (0.029, 0.007, 0.024), "Trim", 0.003, root=self.shaft)
        for center in [h - 0.006, h + 0.006]:
            self.put(
                _ring(0.0359, 0.006, 0.003), (0, 0, center), "Trim", root=self.shaft
            )
            self.put(
                _ring(0.0363, 0.001, 0.001),
                (0, 0, center + 0.0018),
                "Steel",
                root=self.shaft,
            )
        self.box(
            (0, -0.034, h), (0.022, 0.005, 0.022), "Chassis", 0.002, root=self.shaft
        )
        for x in (-0.006, 0.006):
            self.cylinder(
                (x, -0.037, h), 0.0021, 0.0016, "Steel", y=True, root=self.shaft
            )

    def details(self, path, source):
        if source and self.cfg["motion"].get("hand", {}).get("grasp") == "body":
            return
        self.put(_ring(0.03982, 0.001, 0.0018), (0, 0, 0.1393), "Steel", root=path)
        self.put(_ring(0.02715, 0.0013, 0.0017), (0, 0, 0.003), "Steel", root=path)
        if source:
            return
        self.cylinder((0, 0, 0.001), 0.038, 0.002, "Rubber", root=path)
        self.put(_ring(0.040, 0.004, 0.003), (0, 0, 0.002), "Trim", root=path)
        self.put(_ring(0.0305, 0.012, 0.004), (0, 0, 0.006), "Enamel", root=path)
        for i, z in enumerate(np.arange(0.03, 0.131, 0.005)):
            r = 0.0265 + z * 0.0948
            width = 0.010 if i % 4 == 0 else 0.004
            angle = -0.54
            mark = _box((width, 0.0009, 0.0007), 0)
            self.put(
                mark,
                (r * math.sin(angle), -r * math.cos(angle), z),
                "Gauge",
                (angle, [0, 0, 1]),
                root=path,
            )

    def mixer(self):
        from .stirrer import paddle

        # Motor, bridge and carriage translate with the physical impeller.
        # The head rotates only the chuck and the shaft.
        self.box((0.194, 0.062, 0.176), (0.024, 0.037, 0.352), "Chassis", 0.005)
        self.box((0.194, 0.062, 0.009), (0.039, 0.049, 0.018), "Trim", 0.005)
        self.box((0.194, 0.042, 0.176), (0.012, 0.005, 0.335), "Steel", 0.002)
        self.box((0.194, 0.062, 0.352), (0.027, 0.038, 0.007), "Enamel", 0.003)
        head = "/World/Spindle"
        carriage = "/World/Carriage"
        shaft = "/World/Stirrer"
        self.spindle_pose = _transform(self.stage, head)
        self.guide_pose = _transform(self.stage, carriage)
        self.stir_pose = _transform(self.stage, shaft)
        p = paddle()
        _mesh(
            self.stage,
            shaft + "/Blade",
            self.materials["Steel"],
            (p.vertices, p.faces, p.vertex_normals),
        )
        self.cylinder((0, 0, 0.144), 0.009, 0.010, "Trim", root=shaft)
        self.cylinder((0, 0, 0.176), 0.021, 0.057, "Enamel", root=head)
        self.cylinder((0, 0, 0.175), 0.022, 0.035, "Chassis", root=head)
        self.cylinder((0, 0, 0.195), 0.0213, 0.006, "Trim", root=head)
        self.cylinder((0, 0, 0.206), 0.016, 0.005, "Steel", root=head)
        self.box((0, 0.033, 0.176), (0.028, 0.063, 0.021), "Trim", 0.006, root=head)
        self.box((0, 0.054, 0.176), (0.035, 0.025, 0.036), "Enamel", 0.004, root=head)
        self.box(
            (0.14, 0.057, 0.176), (0.127, 0.02, 0.023), "Chassis", 0.003, root=carriage
        )
        self.box(
            (0.139, 0.045, 0.176), (0.123, 0.006, 0.009), "Steel", 0.003, root=carriage
        )
        self.box(
            (0.194, 0.060, 0.176), (0.035, 0.049, 0.041), "Trim", 0.005, root=carriage
        )

    def advance_mixer(self, pose, i):
        self.stir_pose(pose, i)
        self.spindle_pose(np.r_[pose[:3], 0, 0, 0, 1], i)
        self.guide_pose(np.r_[self.origin[:2], pose[2], 0, 0, 0, 1], i)

    def bench(self):
        if split_service(self.cfg):
            self.fixed = self.root + "/Pantry"
            _pantry.kitchen(self)
            self.fixed = self.root
            return

        self.box((0.0, 0.0, -0.084), (3.65, 1.93, 0.051), "Table")
        rear = 0.51 if self.hand else 0.0
        self.box((0.0, 0.36 + rear, 0.34), (6.0, 0.04, 1.6), "Wall")
        if self.lab:
            for x in np.arange(-2.45, 2.5, 0.098):
                for z in np.arange(-0.015, 1.03, 0.098):
                    self.box((x, 0.335 + rear, z), (0.096, 0.009, 0.096), "Back", 0.003)
            for x in (-0.305, 0.417) if self.hand else (-0.195, 0.277):
                self.box((x, 0.174, -0.042), (0.085, 0.075, 0.032), "Chassis", 0.007)
                for dx in (-0.022, 0, 0.022):
                    self.cylinder((x + dx, 0.174, 0.023), 0.009, 0.103, "Enamel")
                    self.cylinder((x + dx, 0.174, 0.077), 0.011, 0.017, "Trim")
        else:
            for x in np.arange(-2.53, 2.55, 0.044):
                self.box((x, 0.325 + rear, 0.35), (0.039, 0.015, 0.88), "Back", 0.004)
            jars = (-0.535, 0.412) if self.hand else (-0.25, 0.26)
            if self.cfg["motion"].get("hand", {}).get("grasp") == "body":
                jars = (-0.62, 0.412)
            for x in jars:
                self.cylinder((x, 0.235, 0.016), 0.046, 0.148, "Enamel")
                self.cylinder((x, 0.235, 0.093), 0.047, 0.009, "Trim")
                self.cylinder((x, 0.235, 0.101), 0.021, 0.011, "Chassis")
                self.put(_ring(0.0462, 0.003, 0.001), (x, 0.235, 0.072), "Trim")

    def display(self):
        # Physical seven-segment thermometers recessed in the instrument fascia.
        self.panels = []
        for x, mat in (
            (0.0, "Warm"),
            (self.cfg["cups"]["dest"]["pos_zup"][0] - self.origin[0], "LED"),
        ):
            self.box((x, -0.095, -0.026), (0.076, 0.004, 0.033), "Steel", 0.0015)
            self.box((x, -0.097, -0.026), (0.072, 0.003, 0.029), "Black", 0.0014)
            groups = []
            for dx in (-0.024, -0.010, 0.007, 0.023):
                segments = []
                # a,b,c,d,e,f,g clockwise from the top, then middle
                for u, v in [
                    (0, 2),
                    (1, 1),
                    (1, -1),
                    (0, -2),
                    (-1, -1),
                    (-1, 1),
                    (0, 0),
                ]:
                    size = (
                        (0.0075, 0.0006, 0.0016) if u == 0 else (0.0016, 0.0006, 0.0071)
                    )
                    at = (x + dx + 0.00465 * u, -0.099, -0.026 + 0.0047 * v)
                    self.box(at, size, "Rubber")
                    seg = self.box((at[0], at[1] - 0.00036, at[2]), size, mat)
                    segments.append(seg.CreateVisibilityAttr())
                groups.append(segments)
            self.cylinder((x - 0.0015, -0.0995, -0.035), 0.0011, 0.00075, mat, y=True)
            self.put(
                _ring(0.00175, 0.0005, 0.00075),
                (x + 0.0178, -0.0993, -0.014),
                mat,
                (math.pi / 2, [1, 0, 0]),
            )
            self.panels.append(groups)

    def temperatures(self, i, source, dest):
        codes = (
            "abcdef",
            "bc",
            "abdeg",
            "abcdg",
            "bcfg",
            "acdfg",
            "acdefg",
            "abc",
            "abcdefg",
            "abcdfg",
        )
        for groups, temp in zip(self.panels, [source, dest]):
            digits = f"{round(10 * temp):03d}"
            if len(digits) != 3:
                raise ValueError("thermometer is out of range")
            for segments, code in zip(
                groups, [*(codes[int(d)] for d in digits), "adef"]
            ):
                for letter, attr in zip("abcdefg", segments):
                    attr.Set("inherited" if letter in code else "invisible", i)


_STOPS = [20.0, 27.0, 35.0, 45.0, 60.0]
_PALETTE = np.array(
    [
        [0.29, 0.57, 1.0],
        [0.49, 0.90, 1.0],
        [1.0, 0.81, 0.33],
        [1.0, 0.55, 0.28],
        [1.0, 0.30, 0.245],
    ]
)


def _temperature_ramp(stage, root, water):
    """Small one-dimensional transfer function, generated alongside the stage."""
    from PIL import Image

    line = np.stack(
        [np.interp(np.linspace(20.0, 60.0, 256), _STOPS, c) for c in _PALETTE.T], axis=1
    )
    texture = root / "temperature.png"
    pixels = np.broadcast_to(np.rint(line * 255.0).astype(np.uint8), (16, 256, 3))
    Image.fromarray(pixels).save(texture)
    shader = UsdShade.Shader.Get(stage, "/World/Looks/Water/MDL")
    shader.CreateInput("glass_color_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./" + texture.name)
    )
    return UsdGeom.PrimvarsAPI(water).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    )


def _color(vertices, points, temperature, dx):
    neighbors = np.arange(1, min(16, len(points)) + 1)
    distances, ids = cKDTree(points).query(vertices, k=neighbors)
    weights = np.exp(-0.5 * (distances / (1.3 * dx)) ** 2)
    values = (weights * temperature[ids]).sum(1) / weights.sum(1)
    rgb = np.stack([np.interp(values, _STOPS, c) for c in _PALETTE.T], axis=1)
    # Texel centers avoid wrap at either end of the transfer function.
    u = (0.5 + 255.0 * np.clip((values - 20.0) / 40.0, 0.0, 1.0)) / 256.0
    uv = np.column_stack([u, np.full_like(u, 0.5)])
    return rgb.astype(np.float32), uv.astype(np.float32)


def export(root: Path, indices=None):
    stage = Usd.Stage.CreateNew(str(root / "station.usdc"))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    validate_glass_exterior(cfg)
    stats = json.loads((root / "metrics.json").read_text())
    report = json.loads((root / "summary.json").read_text())
    if not report["native_verification"]:
        raise ValueError("requires a verified scene")
    if "hand" in cfg["motion"] and not report.get("grasp", {}).get("success"):
        raise ValueError("a free-cup film requires its contact record")
    if indices is None:
        indices = range(report["frames"])
    station = Station(stage, cfg)
    arm = ArmView(stage, cfg) if station.hand else None
    water = _mesh(stage, "/World/Liquid", station.materials["Water"])
    if station.lab:
        texcoords = _temperature_ramp(stage, root, water)
        colors = UsdGeom.PrimvarsAPI(water).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, "vertex"
        )
    audit = []
    with h5py.File(root / "states.h5") as h5:
        mass = h5["particle_mass_kg"][:]
        volume = float(mass[0] / cfg["particles"]["density"])
        for i, index in enumerate(indices):
            frame = h5[str(index)]
            source = frame["source"][:]
            target = frame["target"][:]
            if arm is not None:
                k = round(index * h5.attrs["contact_rate_hz"] / report["fps"])
                arm.set(h5["contact"][k], i)
            station.source_pose(source, i)
            station.receiver_pose(target, i)
            if "stirrer" in cfg:
                station.advance_mixer(frame["stirrer"][:], i)
            points = frame["xyz"][:]
            if len(points) != len(mass):
                raise ValueError("particle IDs cannot be filtered in presentation")
            surface, info = water_surface(points, volume, cfg, source, target)
            vertices = surface.vertices
            _geometry(water, vertices, surface.faces, surface.vertex_normals, i)
            if station.lab:
                from demos.laboratory.thermal_partial_pour.task import (
                    CupGeometry,
                    rotation_xyzw,
                )

                dims = cfg["cups"]["collision"]
                geometry = CupGeometry(
                    **{k: dims[k] for k in CupGeometry.__dataclass_fields__}
                )
                mask = geometry.contains(
                    (points - source[:3]) @ rotation_xyzw(source[3:])
                )
                temp = frame["temperature"][:]
                rgb, uv = _color(
                    vertices, points, temp, cfg["particles"]["grid_spacing"]
                )
                texcoords.Set(Vt.Vec2fArray.FromNumpy(uv), i)
                colors.Set(Vt.Vec3fArray.FromNumpy(rgb), i)
                station.temperatures(
                    i,
                    np.average(temp[mask], weights=mass[mask]),
                    stats[2 * index]["destination_mean_temperature_c"],
                )
            audit.append(dict(frame=index, **info))
            if not i % 20:
                print(
                    i,
                    "surface triangles",
                    len(surface.faces),
                    "bounds",
                    points.min(0),
                    points.max(0),
                    flush=True,
                )
    eye = np.array([0.42 if station.lab else 0.36, -1.025, 0.32])
    target = np.array([0.296 if station.lab else 0.25, -0.100, 0.112])
    times = [i / report["fps"] for i in indices] if station.lab else None
    if "stirrer" in cfg:
        target[2] = 0.149
    if station.hand:
        _arm_camera(stage, cfg, [i / report["fps"] for i in indices])
    else:
        _camera(stage, eye, target, 0.478 if "stirrer" in cfg else 0.412, times)
    stage.SetFramesPerSecond(report["fps"])
    stage.SetTimeCodesPerSecond(report["fps"])
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(indices) - 1)
    stage.GetRootLayer().Save()
    (root / "surface.json").write_text(json.dumps(audit, indent=2) + "\n")
    (root / "capture.json").write_text(
        json.dumps(
            {
                "frames": len(indices),
                "fps": report["fps"],
                "stage": str((root / "station.usdc").resolve()),
                "surface": "Wall and thin-sheet normalization with compact support for all particles",
                "temperature": "16 nearest particles at each mesh vertex, dielectric false-color lookup, mass-weighted bulk thermometers"
                if station.lab
                else None,
            },
            indent=2,
        )
        + "\n"
    )


def _render_service(root, python, samples, *, resolution=(1920, 1080), write_png=False,
                    device="cuda:0", max_bounces=12, denoise=True, oidn_library=None):
    from litchisim.render.ovrtx.stage import render_usd

    capture = json.loads((root / "capture.json").read_text())
    environment = root / "window.usda"
    _pantry.lighting(environment, capture["fps"])
    return render_usd(
        Path(capture["stage"]), root / "film",
        start=0, end=capture["frames"] - 1, fps=capture["fps"],
        resolution=resolution, samples=samples, max_bounces=max_bounces,
        denoise=denoise, oidn_library=oidn_library, path_tracing_caches=False,
        texture_streaming=False, write_png=write_png, environment=environment,
        studio_lights=False, device=device, python=python,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--python", type=Path, help="OVRTX interpreter. Omit for USDC export only."
    )
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()
    export(args.root)
    if args.python and split_service(yaml.safe_load((args.root / "config.yaml").read_text())):
        _render_service(args.root, args.python.absolute(), args.samples)
    elif args.python:
        from litchisim.render.ovrtx.stage import render_usd

        capture = json.loads((args.root / "capture.json").read_text())
        render_usd(
            Path(capture["stage"]),
            args.root / "film",
            start=0,
            end=capture["frames"] - 1,
            fps=capture["fps"],
            resolution=(1280, 720),
            samples=args.samples,
            max_bounces=12,
            denoise=True,
            path_tracing_caches=False,
            light_scale=1.0,
            device="cuda:0",
            python=args.python.absolute(),
        )
