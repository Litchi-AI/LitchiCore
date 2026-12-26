"""Compose an aerated faucet on the measured rigid episode for OVRTX."""

import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from litchisim.render.ovrtx.stage import _camera_fill_lights

from .aerator import ORIGIN, PIVOT, YAW
from .surface import extract


def material(s, name, color, rough, glass=False, thin=False):
    path = "/FaucetWater/" + name
    m = UsdShade.Material.Define(s, path)
    sh = UsdShade.Shader.Define(s, path + "/Preview")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if name == "EntrainedAir":
        # Diffuse in-scattering closure at the bubble packets, never the water surface.
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(0.188, 0.194, 0.194)
        )
    if name == "Runoff" and not glass:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.37)
        sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.76)
        sh.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.063)
        sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.333)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    if glass:
        shader = UsdShade.Shader.Define(s, path + "/Dielectric")
        shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
        shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
        for key, value in {
            "glass_ior": 1.333,
            "glass_color": color,
            "reflection_color": (1.0, 1.0, 1.0),
            "frosting_roughness": rough,
            "depth": 0.0,
            "thin_walled": thin,
            "enable_opacity": False,
            "cutout_opacity": 1.0,
        }.items():
            if isinstance(value, tuple):
                shader.CreateInput(key, Sdf.ValueTypeNames.Color3f).Set(
                    Gf.Vec3f(*value)
                )
            else:
                shader.CreateInput(
                    key,
                    Sdf.ValueTypeNames.Bool
                    if isinstance(value, bool)
                    else Sdf.ValueTypeNames.Float,
                ).Set(value)
        for slot in (
            m.CreateSurfaceOutput,
            m.CreateVolumeOutput,
            m.CreateDisplacementOutput,
        ):
            slot("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return m


def make_geo(s, name, mat):
    geo = UsdGeom.Mesh.Define(s, "/FaucetWater/" + name)
    geo.CreateSubdivisionSchemeAttr("none")
    geo.CreateDoubleSidedAttr(False)
    geo.SetNormalsInterpolation("vertex")
    UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(mat)
    return geo


def update(g, parts, t):
    xyz, f, n = parts
    g.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(xyz)), t)
    g.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(n)), t)
    g.CreateFaceVertexCountsAttr().Set(
        Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")), t
    )
    g.CreateFaceVertexIndicesAttr().Set(
        Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel())), t
    )
    g.CreateExtentAttr().Set(
        Vt.Vec3fArray.FromNumpy(np.array((xyz.min(0), xyz.max(0)))), t
    )


def camera(c, values, t):
    az, el, dist, x, y, z = values
    a, b = math.radians(az), math.radians(el)
    target = Gf.Vec3d(x, y, z)
    eye = (
        target
        + Gf.Vec3d(-math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b))
        * dist
    )
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
    c.GetAttribute("xformOp:translate").Set(eye, t)
    c.GetAttribute("xformOp:orient").Set(view.GetInverse().ExtractRotationQuat(), t)
    c.GetAttribute("focalLength").Set(21.61745, t)


def assemble(
    episode, output, data, nframes, spacing, fps, *, detail=False, scatter=True
):
    """Author a stronger layer over the current capture without altering the bundle."""
    stage = Usd.Stage.CreateNew(str(output))
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [str(episode)]
    stage.SetFramesPerSecond(fps)
    stage.SetTimeCodesPerSecond(fps)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    env = "/World/envs/env_0/"
    key = stage.DefinePrim("/OVRTXStudio/Key", "DistantLight")
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(34, 21, 6))
    key.CreateAttribute("inputs:angle", Sdf.ValueTypeNames.Float, custom=False).Set(
        18.0
    )
    key.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float, custom=False).Set(
        585.0
    )
    key.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f, custom=False).Set(
        Gf.Vec3f(1.0)
    )
    fill = stage.DefinePrim("/OVRTXStudio/Fill", "DomeLight")
    fill.CreateAttribute(
        "inputs:intensity", Sdf.ValueTypeNames.Float, custom=False
    ).Set(200.0)
    fill.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f, custom=False).Set(
        Gf.Vec3f(1.0)
    )
    rim = stage.DefinePrim("/OVRTXStudio/Rim", "RectLight")
    for keyname, val in [("height", 0.145), ("width", 1.6), ("intensity", 1450.0)]:
        rim.CreateAttribute(
            "inputs:" + keyname, Sdf.ValueTypeNames.Float, custom=False
        ).Set(val)
    rim.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f, custom=False).Set(
        Gf.Vec3f(0.92, 0.98, 1.0)
    )
    UsdGeom.Xformable(rim).AddTranslateOp().Set(Gf.Vec3d(0.17, 0.21, 0.56))

    def get(name):
        prim = stage.GetPrimAtPath(env + name)
        if not prim:
            raise ValueError(f"Expected a native faucet capture with {name}")
        return prim

    for name in ("running_water", "aerated_core"):
        get(name).SetActive(False)
    # Only the spout swivels. Preserve the hand, handles and deck from the capture.
    axis = Gf.Vec3d(0, 0, 1)
    turn = Gf.Rotation(axis, YAW).GetQuat()
    center = Gf.Vec3d(*PIVOT)
    for name in ("spout", "aerator", "screen"):
        prim = get(name)
        tr = prim.GetAttribute("xformOp:translate")
        q = prim.GetAttribute("xformOp:orient")
        tr.Set(center + turn.Transform(tr.Get(0) - center))
        q.Set(turn * q.Get(0))
    outlet = np.array(get("aerator").GetAttribute("xformOp:translate").Get(0)) - [
        0,
        0,
        0.008,
    ]

    if np.linalg.norm(outlet - ORIGIN) > 1.0e-5:
        raise ValueError("Particle inlet and captured nozzle do not coincide")
    lens = get("camera_evaluation_camera")
    _camera_fill_lights(stage, lens.GetPath())
    framing = (
        (24, 48, 0.436, 0.061, -0.031, -0.024)
        if detail
        else (18, 31, 0.767, -0.023, 0.001, 0.076)
    )
    camera(lens, framing, Usd.TimeCode.Default())
    UsdGeom.Xform.Define(stage, "/FaucetWater")
    clear = material(stage, "Water", (0.998, 0.999, 1.0), 0.045, True, True)
    slick = material(stage, "Runoff", (0.072, 0.142, 0.127), 0.076)
    air = material(stage, "EntrainedAir", (0.84, 0.91, 0.93), 0.48)
    meshes = [
        make_geo(stage, n, mat)
        for n, mat in [
            ("Jet", clear),
            ("Sheet", slick),
            ("Droplets", clear),
            ("Microbubbles", air),
        ]
    ]

    for frame in range(nframes):
        for mesh, part in zip(meshes, extract(data, frame, spacing), strict=True):
            if scatter or mesh is not meshes[-1]:
                update(mesh, part, frame)
    # render_usd composes the episode below this environment layer.
    layer.subLayerPaths = []
    layer.Save()
