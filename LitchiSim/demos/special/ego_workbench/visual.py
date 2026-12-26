"""Offline, metre-scale USD export from recorded states for LitchiSim OVRTX."""
from functools import lru_cache
import math
from pathlib import Path

import numpy as np


@lru_cache(None)
def _unit(kind):
    import trimesh

    if kind == "box":
        mesh = trimesh.creation.box()
    elif kind == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=2)
    else:
        mesh = trimesh.creation.cylinder(radius=1, height=1, sections=32)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32)


class Geometry:
    def __init__(self):
        self.shapes = []
        self.view = None

    def camera(self, eye, target, fov=40):
        self.view = (eye, target, fov)

    def mesh(self, vertices, triangles, color):
        if isinstance(color, str):
            color = tuple(v / 255 for v in bytes.fromhex(color.lstrip("#")))
        style = color[3] if len(color) == 4 else "matte"
        srgb = np.asarray(color[:3], dtype=float).clip(0, 1)
        rgb = np.where(srgb > .04045, ((srgb + .055) / 1.055)**2.4, srgb / 12.92)
        self.shapes.append((np.asarray(vertices, np.float32), np.asarray(triangles, np.int32),
                            tuple(map(float, rgb)), style))

    def box(self, center, size, color, rot=None):
        v, f = _unit("box")
        p = v * size
        if rot is not None:
            p = p @ np.asarray(rot).T
        self.mesh(p + center, f, color)

    def sphere(self, center, radius, color):
        v, f = _unit("sphere")
        self.mesh(v * radius + center, f, color)

    def cylinder(self, a, b, radius, color):
        a, b = np.asarray(a), np.asarray(b)
        z = b - a
        x = np.cross(z, (0, 1, 0) if abs(z[1]) < abs(z[2]) else (0, 0, 1))
        x = x / max(1e-12, np.linalg.norm(x))
        y = np.cross(z, x) / max(1e-12, np.linalg.norm(z))
        v, f = _unit("cylinder")
        self.mesh(v @ np.stack([x * radius, y * radius, z]) + (a+b)*.5, f, color)

    def line(self, points, radius, color):
        for a, b in zip(points, points[1:]):
            self.cylinder(a, b, radius, color)


def export(path, frames, fps, aspect):
    """Author a fixed list of meshes. Only animated attributes get time samples."""
    from pxr import Gf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetFramesPerSecond(fps)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetStartTimeCode(0)
    UsdGeom.Xform.Define(stage, "/World")
    attrs = []
    previous = None
    for t, g in enumerate(frames):
        if t == 0:
            eye, target, fov = g.view
            lens = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
            lens.CreateClippingRangeAttr(Gf.Vec2f(.003, 50.))
            lens.CreateHorizontalApertureAttr(24 * aspect)
            lens.CreateVerticalApertureAttr(24.)
            lens.CreateFocalLengthAttr(12. / math.tan(math.radians(fov) / 2))
            view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)),
                                          Gf.Vec3d(*map(float, target)), Gf.Vec3d(0, 0, 1))
            lens.AddTransformOp().Set(view.GetInverse())
        elif len(g.shapes) != len(attrs):
            raise ValueError(f"Mesh count changed at frame {t} from {len(attrs)} to {len(g.shapes)}")
        for i, (v, f, rgb, style) in enumerate(g.shapes):
            if t == 0:
                mesh = UsdGeom.Mesh.Define(stage, f"/World/o{i}")
                mesh.CreateSubdivisionSchemeAttr("none")
                mesh.CreateDoubleSidedAttr(True)
                mat = UsdShade.Material.Define(stage, f"/World/m{i}")
                shader = UsdShade.Shader.Define(stage, f"/World/m{i}/surface")
                shader.CreateIdAttr("UsdPreviewSurface")
                from pxr import Sdf
                color = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
                roughness = dict(metal=.29, glass=.14, rubber=.52, wood=.46,
                                 ceramic=.26, cloth=.84).get(style, .44)
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
                if style == "metal":
                    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.72)
                if style == "glass":
                    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(.58)
                if style == "emissive":
                    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(rgb)
                mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
                attrs.append((mesh.CreatePointsAttr(), mesh.CreateFaceVertexCountsAttr(),
                              mesh.CreateFaceVertexIndicesAttr(), color))
            points, counts, indices, color = attrs[i]
            # Held frames before an attribute change must survive interpolation.
            old = previous[i] if previous else (None, None, None, None)
            if not np.array_equal(v, old[0]):
                if not np.isfinite(v).all():
                    raise ValueError(f"Non-finite geometry at {t}/{i}")
                if t > 1:
                    points.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(old[0])), t-1)
                points.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v)), t)
            if not np.array_equal(f, old[1]):
                counts.Set(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)), t)
                indices.Set(Vt.IntArray.FromNumpy(f.ravel()), t)
            if rgb != old[2]:
                if t > 1:
                    color.Set(Gf.Vec3f(*old[2]), t-1)
                color.Set(Gf.Vec3f(*rgb), t)
        previous = g.shapes
    stage.SetEndTimeCode(t)
    stage.GetRootLayer().Save()
    return t


def render(module, task, records, output, *, width=768, height=512, fps=30,
           samples=8, python=None, device="cuda:0", light_scale=1.0):
    from litchisim.render.ovrtx.stage import render_usd

    def frames():
        for state in records:
            geometry = Geometry()
            module.draw(task, state, geometry)
            yield geometry

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose an empty render directory: {output}")
    path = output / "source.usdc"
    end = export(path, frames(), fps, width / height)
    return render_usd(path, output, start=0, end=end, fps=fps, resolution=(width, height),
                      samples=samples, max_bounces=4, denoise=True,
                      light_scale=light_scale, python=python, device=device)
