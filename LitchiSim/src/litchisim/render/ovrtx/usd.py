"""Self-contained USD authoring for OVRTX replay bundles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def mesh_asset_key(data: dict[str, Any]) -> str:
    """Identify immutable geometry and material content, independent of body name.

    Keep every authoring input in the key: sharing geometry alone would merge
    differently colored or textured objects. Arrays are normalized by callers.
    """
    digest = hashlib.sha256()
    for name in (
        "vertices", "faces", "color", "solid", "normals", "vertex_colors",
        "texcoords", "albedo_texture",
    ):
        value = data[name]
        if value is None:
            descriptor = [name, None]
        else:
            array = np.ascontiguousarray(value)
            descriptor = [name, array.dtype.str, array.shape]
        digest.update(json.dumps(descriptor).encode("utf-8"))
        if value is not None:
            digest.update(array)
    return digest.hexdigest()


def safe_prim_name(name: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_") or "mesh"
    if base[0].isdigit():
        base = f"mesh_{base}"
    candidate = base
    if candidate in used:
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
        candidate = f"{base}_{digest}"
    used.add(candidate)
    return candidate


def _connect_material(
    stage: Usd.Stage,
    mesh: UsdGeom.Mesh,
    data: dict[str, Any],
    texture_name: str | None,
) -> None:
    material = UsdShade.Material.Define(stage, "/Asset/Looks/Material")
    surface = UsdShade.Shader.Define(stage, "/Asset/Looks/Material/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    diffuse = surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)

    if texture_name is not None:
        reader = UsdShade.Shader.Define(stage, "/Asset/Looks/Material/Texcoord")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        texture = UsdShade.Shader.Define(stage, "/Asset/Looks/Material/Albedo")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture_name)
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        diffuse.ConnectToSource(texture.ConnectableAPI(), "rgb")
        # Later frames of a material may introduce transparency even when its first map is opaque.
        if data["albedo_texture"].shape[-1] == 4:
            surface.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(), "a")
    elif data["vertex_colors"] is not None:
        reader = UsdShade.Shader.Define(stage, "/Asset/Looks/Material/DisplayColor")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
        diffuse.ConnectToSource(reader.ConnectableAPI(), "result")
    else:
        color = np.asarray(data["color"], dtype=np.float32).reshape(-1)
        diffuse.Set(Gf.Vec3f(*color[:3].tolist()))

    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def write_mesh_asset(
    path: Path,
    safe_name: str,
    data: dict[str, Any],
) -> str | None:
    """Write one fixed-topology visual mesh and return its texture filename."""

    texture_name: str | None = None
    if data["albedo_texture"] is not None:
        texture_name = f"{safe_name}_albedo.png"
        Image.fromarray(data["albedo_texture"]).save(path.parent / texture_name)

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Asset/Geometry")
    vertices = data["vertices"]
    faces = data["faces"]
    mesh.CreatePointsAttr([Gf.Vec3f(*row.tolist()) for row in vertices])
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    collision = UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    collision.CreateCollisionEnabledAttr(False)

    normals = data["normals"]
    if normals is not None:
        mesh.CreateNormalsAttr([Gf.Vec3f(*row.tolist()) for row in normals])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    colors = data["vertex_colors"]
    if colors is not None:
        primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
        )
        primvar.Set([Gf.Vec3f(*row[:3].tolist()) for row in colors])
    texcoords = data["texcoords"]
    if texcoords is not None:
        primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        primvar.Set([Gf.Vec2f(*row.tolist()) for row in texcoords])
    _connect_material(stage, mesh, data, texture_name)
    stage.GetRootLayer().Save()
    return texture_name


def set_mdl_surface(material, shader_path, source_asset, identifier, parameters):
    """Author the supported MDL surface, volume and displacement outputs.

    ``Path`` values are textures: names with ``color`` hold sRGB colours, all others plain data.
    """
    shader = UsdShade.Shader.Define(material.GetPrim().GetStage(), shader_path)
    shader.SetSourceAsset(Sdf.AssetPath(source_asset), "mdl")
    shader.SetSourceAssetSubIdentifier(identifier, "mdl")
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for name, value in parameters.items():
        if isinstance(value, Path):
            texture = shader.CreateInput(name, Sdf.ValueTypeNames.Asset)
            texture.Set(Sdf.AssetPath(value.as_posix()))
            texture.GetAttr().SetColorSpace("sRGB" if "color" in name else "raw")
            if identifier == "OmniSurface" and "color" not in name and "normal" not in name:
                # OmniSurface reads scalar maps from alpha, which is 1 here; mode 1 takes the red channel.
                shader.CreateInput(f"{name}_alpha_mode", Sdf.ValueTypeNames.Int).Set(1)
            continue
        if isinstance(value, bool):
            kind, typed = Sdf.ValueTypeNames.Bool, value
        elif isinstance(value, (list, tuple, np.ndarray)) and len(value) == 2:
            kind, typed = Sdf.ValueTypeNames.Float2, Gf.Vec2f(*map(float, value))
        elif isinstance(value, (list, tuple, np.ndarray)):
            kind, typed = Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*map(float, value))
        else:
            kind, typed = Sdf.ValueTypeNames.Float, float(value)
        shader.CreateInput(name, kind).Set(typed)
    for output in (material.CreateSurfaceOutput, material.CreateVolumeOutput, material.CreateDisplacementOutput):
        output("mdl").ConnectToSource(shader.ConnectableAPI(), "out")


def _object_material(stage, xform, item):
    """Apply authored finishes per instance, including when mesh assets are shared."""
    pbr = (item.get("metadata") or {}).get("pbr") or {}
    if not isinstance(pbr, dict) or not pbr:
        return
    path = xform.GetPath().AppendPath("Looks/Material")
    surface = UsdShade.Shader.Get(stage, path.AppendChild("Surface"))
    if not surface:
        return
    for name in ("roughness", "metallic", "clearcoat", "clearcoatRoughness"):
        value = pbr.get(name)
        if isinstance(value, (int, float)):
            surface.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)
    if "omni_glass" in pbr:
        set_mdl_surface(UsdShade.Material.Get(stage, path), path.AppendChild("Glass"),
                        "OmniGlass.mdl", "OmniGlass", pbr["omni_glass"])


def _set_xform(xform: UsdGeom.Xform, pose: np.ndarray) -> None:
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*pose[:3].tolist()))
    x, y, z, w = pose[3:]
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(float(w), Gf.Vec3d(float(x), float(y), float(z)))
    )


def write_animation_stage(
    path: Path,
    root: Path,
    manifest: dict[str, Any],
    object_poses: np.ndarray,
    camera_poses: np.ndarray,
    camera: dict[str, Any],
    texture_index: np.ndarray | None,
) -> None:
    """Write a bundle as time-sampled USD for the native OVRTX worker.

    Frame ``i`` is time code ``i`` at the bundle FPS. Per-frame albedo maps
    (bundle v2) are held time samples of the textured material's
    ``inputs:file``; the worker re-evaluates them with each frame's USD time.
    """

    frames = len(object_poses)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(float(manifest["fps"]))
    stage.SetFramesPerSecond(float(manifest["fps"]))
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(frames - 1)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    def animate(xform: UsdGeom.Xformable, poses: np.ndarray) -> None:
        translate = xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        orient = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        for frame, pose in enumerate(poses):
            x, y, z, w = (float(value) for value in pose[3:])
            translate.Set(Gf.Vec3d(*pose[:3].tolist()), frame)
            orient.Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)), frame)

    for item in manifest["objects"]:
        index = int(item["index"])
        xform = UsdGeom.Xform.Define(stage, f"/World/{item['prim_name']}")
        xform.GetPrim().GetReferences().AddReference(
            str((root / item["asset"]).resolve())
        )
        _object_material(stage, xform, item)
        animate(xform, object_poses[:, index])
        sequence = item.get("texture_sequence")
        if sequence is None or texture_index is None:
            continue
        # Shader path from write_mesh_asset, remapped by the reference.
        shader = stage.OverridePrim(
            xform.GetPath().AppendPath(Sdf.Path("Looks/Material/Albedo"))
        )
        file_input = shader.CreateAttribute(
            "inputs:file", Sdf.ValueTypeNames.Asset, custom=False
        )
        previous = None
        for frame, texture in enumerate(texture_index[:, index].tolist()):
            if texture != previous:
                file_input.Set(
                    Sdf.AssetPath(str((root / sequence[texture]).resolve())), frame
                )
                previous = texture

    lens = UsdGeom.Camera.Define(stage, f"/World/{camera['prim_name']}")
    animate(lens, camera_poses)
    lens.CreateHorizontalApertureAttr(float(camera["horizontal_aperture"]))
    lens.CreateVerticalApertureAttr(float(camera["vertical_aperture"]))
    lens.CreateFocalLengthAttr(float(camera["focal_length"]))
    lens.CreateClippingRangeAttr(Gf.Vec2f(*camera["clipping_range_m"]))
    stage.GetRootLayer().Save()


def write_inspection_stage(
    path: Path,
    objects: list[dict[str, Any]],
    cameras: list[dict[str, Any]],
    first_object_poses: np.ndarray,
    first_camera_poses: np.ndarray,
) -> None:
    """Write the first replay frame as a portable inspection stage."""

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/envs")
    UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    for pose, item in zip(first_object_poses, objects, strict=True):
        xform = UsdGeom.Xform.Define(
            stage, f"/World/envs/env_0/{item['prim_name']}"
        )
        xform.GetPrim().GetReferences().AddReference(f"./{item['asset']}")
        _object_material(stage, xform, item)
        _set_xform(xform, pose)
    for pose, item in zip(first_camera_poses, cameras, strict=True):
        camera = UsdGeom.Camera.Define(
            stage, f"/World/envs/env_0/{item['prim_name']}"
        )
        _set_xform(UsdGeom.Xform(camera.GetPrim()), pose)
        camera.CreateHorizontalApertureAttr(float(item["horizontal_aperture"]))
        camera.CreateVerticalApertureAttr(float(item["vertical_aperture"]))
        camera.CreateFocalLengthAttr(float(item["focal_length"]))
        camera.CreateClippingRangeAttr(Gf.Vec2f(*item["clipping_range_m"]))
    stage.GetRootLayer().Save()
