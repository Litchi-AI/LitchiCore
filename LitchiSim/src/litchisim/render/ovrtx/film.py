"""USD authoring for photographic OVRTX films: stages, OmniSurface looks, meshes, area lights and a camera."""
from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from .usd import set_mdl_surface


def vec3(x):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x, np.float32))


def matrix(pose):
    """USD matrix of a 4x4 column-vector pose."""
    return Gf.Matrix4d(np.asarray(pose, float).T.tolist())


def new_stage(path, *, frames=None, fps=None):
    """A z-up stage in metres. Keep lights in a second stage: ``render_usd`` honours only its environment layer's."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    if fps is not None:                                 # a sublayer without its own rate is silently stretched
        stage.SetTimeCodesPerSecond(fps)
        stage.SetFramesPerSecond(fps)
    if frames is not None:
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(frames - 1)
    return stage


def omni_surface(stage, path, **inputs):
    """An OmniSurface material; ``Path`` values are textures, see ``set_mdl_surface``."""
    material = UsdShade.Material.Define(stage, path)
    set_mdl_surface(material, f"{path}/Surface", "OmniSurface.mdl", "OmniSurface", inputs)
    return material


def set_points(mesh, v, n=None, frame=None):
    at = Usd.TimeCode.Default() if frame is None else Usd.TimeCode(frame)
    mesh.CreatePointsAttr().Set(vec3(v), at)
    mesh.CreateExtentAttr().Set(vec3([np.min(v, 0), np.max(v, 0)]), at)
    if n is not None:
        mesh.CreateNormalsAttr().Set(vec3(np.reshape(n, (-1, 3))), at)


def write_mesh(stage, path, v, f, n=None, uv=None, material=None, *, tile=1.0):
    """Write triangles; one texture tile covers ``tile`` metres.

    ``n`` and ``uv`` hold one row per point, or a (triangles, 3, ...) array with one row per corner.
    """
    f = np.ascontiguousarray(f, np.int32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))

    def layout(x):
        return UsdGeom.Tokens.faceVarying if np.ndim(x) == 3 else UsdGeom.Tokens.vertex

    set_points(mesh, v, n)
    if n is not None:
        mesh.SetNormalsInterpolation(layout(n))
    if uv is not None:
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, layout(uv))
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(np.reshape(uv, (-1, 2)) / np.asarray(tile, float), np.float32)))
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """4x4 pose of a camera or light whose local -z points from ``eye`` to ``target``."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = (eye - target) / np.linalg.norm(eye - target)
    x = np.cross(up if np.linalg.norm(np.cross(up, z)) > 1e-3 else (0.0, 1.0, 0.0), z)
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3] = np.column_stack([x, np.cross(z, x), z, eye])
    return pose


def area_light(stage, path, size, eye, target, intensity, color=(1.0, 1.0, 1.0), *, up=(0.0, 0.0, 1.0), visible=False):
    """A rectangle of ``(width, height)``, or a disc of one radius, that shines from ``eye`` to ``target``."""
    if np.ndim(size):
        light = UsdLux.RectLight.Define(stage, path)
        light.CreateWidthAttr(float(size[0]))
        light.CreateHeightAttr(float(size[1]))
    else:
        light = UsdLux.DiskLight.Define(stage, path)
        light.CreateRadiusAttr(float(size))
    light.CreateIntensityAttr(float(intensity))
    light.CreateColorAttr(Gf.Vec3f(*map(float, color)))
    light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(visible)
    UsdGeom.Xformable(light).AddTransformOp().Set(matrix(look_at(eye, target, up)))
    return light


def film_camera(stage, path, eyes, targets, focus, lens_mm, f_stop, *, scale=1.0):
    """A full-frame camera focused on the plane through ``focus``. Every argument is one value or one per frame.

    ``scale`` shrinks the lens with a reduced-scale scene.
    """
    rows = [np.atleast_2d(np.asarray(x, float)) for x in (eyes, targets, focus)]
    lens, stop = np.atleast_1d(lens_mm), np.atleast_1d(f_stop)
    count = max(map(len, (*rows, lens, stop)))
    eyes, targets, focus = (np.broadcast_to(x, (count, 3)) for x in rows)
    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(20.25)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 60.0))
    pose = camera.AddTransformOp()
    attributes = camera.CreateFocalLengthAttr(), camera.CreateFStopAttr(), camera.CreateFocusDistanceAttr()
    for i, (eye, target, point, mm, stop) in enumerate(zip(eyes, targets, focus, np.broadcast_to(lens, count),
                                                           np.broadcast_to(stop, count))):
        at = Usd.TimeCode(i) if count > 1 else Usd.TimeCode.Default()
        view = look_at(eye, target)
        pose.Set(matrix(view), at)
        # USD lens lengths are tenths of a scene unit, here a metre, so the f-number grows by 100.
        for attribute, value in zip(attributes, (mm, 100.0 * stop / scale, (eye - point) @ view[:3, 2])):
            attribute.Set(float(value), at)
    return camera
