"""Preprocess the zip tie asset into clean simulation/render assets.

Run with Blender:

    blender --background --python demos/industrial/rod_zip_tie/tools/prepare_asset.py -- \
        --asset-root data/runtime/zip_tie

Outputs:
    data/runtime/zip_tie/zip_tie_clean.fbx
    data/runtime/zip_tie/zip_tie_render.glb
    data/runtime/zip_tie/zip_tie_collision.obj
    data/runtime/zip_tie/zip_tie_asset_report.json
    data/runtime/zip_tie/preview/zip_tie_render_preview.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _argv_after_double_dash() -> list[str]:
    if "--" not in sys.argv:
        return []
    return sys.argv[sys.argv.index("--") + 1:]


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for block in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.cameras,
        bpy.data.lights,
    ):
        for item in list(block):
            block.remove(item)


def _mesh_stats(obj: bpy.types.Object) -> dict:
    mesh = obj.data
    dims = tuple(float(v) for v in obj.dimensions)
    return {
        "name": obj.name,
        "mesh_name": mesh.name,
        "vertices": len(mesh.vertices),
        "faces": len(mesh.polygons),
        "materials": [m.name for m in obj.data.materials if m],
        "dimensions": dims,
        "volume_bbox": dims[0] * dims[1] * dims[2],
    }


def _choose_rest_object(meshes: list[bpy.types.Object]) -> tuple[bpy.types.Object, str]:
    rest_candidates = [
        obj for obj in meshes
        if "rest" in obj.name.lower() or "rest" in obj.data.name.lower()
    ]
    if rest_candidates:
        return max(rest_candidates, key=lambda obj: len(obj.data.polygons)), (
            "selected largest mesh whose object or mesh name contains 'rest'"
        )
    pose_a_candidates = [
        obj for obj in meshes
        if "pose_a" in obj.name.lower()
        or "pose a" in obj.name.lower()
        or obj.name.lower().endswith("_a")
    ]
    if pose_a_candidates:
        return max(pose_a_candidates, key=lambda obj: len(obj.data.polygons)), (
            "no rest-named mesh found; selected pose_A as the straight/rest shape"
        )
    if len(meshes) == 1:
        return meshes[0], "only mesh object in source file"
    return max(meshes, key=lambda obj: len(obj.data.polygons)), (
        "no rest-named mesh found; selected mesh with highest face count"
    )


def _load_image(path: Path):
    if not path.exists():
        return None
    return bpy.data.images.load(str(path), check_existing=True)


def _assign_zip_tie_material(obj: bpy.types.Object, texture_dir: Path) -> None:
    base = _load_image(texture_dir / "zipTie311_Mat_BaseColor.jpg")
    rough = _load_image(texture_dir / "zipTie311_Mat_Roughness.jpg")
    normal = _load_image(texture_dir / "zipTie311_Mat_Normal.jpg")

    mat = bpy.data.materials.new("zip_tie_yellow_pbr")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    if bsdf is not None:
        try:
            bsdf.inputs["Base Color"].default_value = (0.95, 0.68, 0.02, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.86
            if "Metallic" in bsdf.inputs:
                bsdf.inputs["Metallic"].default_value = 0.0
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.25
        except Exception:
            pass

        if base is not None:
            tex = nodes.new("ShaderNodeTexImage")
            tex.name = "zipTie311_BaseColor"
            tex.image = base
            links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

        if rough is not None and "Roughness" in bsdf.inputs:
            tex = nodes.new("ShaderNodeTexImage")
            tex.name = "zipTie311_Roughness"
            tex.image = rough
            tex.image.colorspace_settings.name = "Non-Color"
            links.new(tex.outputs["Color"], bsdf.inputs["Roughness"])

        if normal is not None and "Normal" in bsdf.inputs:
            tex = nodes.new("ShaderNodeTexImage")
            tex.name = "zipTie311_Normal"
            tex.image = normal
            tex.image.colorspace_settings.name = "Non-Color"
            normal_map = nodes.new("ShaderNodeNormalMap")
            normal_map.inputs["Strength"].default_value = 0.55
            links.new(tex.outputs["Color"], normal_map.inputs["Color"])
            links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _select_only(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _apply_and_normalize(obj: bpy.types.Object, target_length: float) -> dict:
    _select_only(obj)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    mesh = obj.data
    verts = [obj.matrix_world @ v.co for v in mesh.vertices]
    mn = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
    mx = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
    dims_before = mx - mn
    longest_before = max(dims_before.x, dims_before.y, dims_before.z)
    scale = target_length / longest_before if longest_before > 0 else 1.0
    center = (mn + mx) * 0.5

    for v in mesh.vertices:
        world = obj.matrix_world @ v.co
        clean = (world - center) * scale
        v.co = obj.matrix_world.inverted() @ clean
    mesh.update()

    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    dims_after = tuple(float(v) for v in obj.dimensions)
    return {
        "target_longest_axis_m": target_length,
        "source_dimensions_blender_units": tuple(float(v) for v in dims_before),
        "source_longest_axis_blender_units": float(longest_before),
        "scale_to_meters": float(scale),
        "clean_dimensions_m": dims_after,
    }


def _set_origin_to_geometry(obj: bpy.types.Object) -> None:
    _select_only(obj)
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    obj.location = (0.0, 0.0, 0.0)


def _export_glb(obj: bpy.types.Object, path: Path) -> None:
    _select_only(obj)
    kwargs = {
        "filepath": str(path),
        "export_format": "GLB",
        "use_selection": True,
        "export_apply": True,
    }
    try:
        bpy.ops.export_scene.gltf(**kwargs, export_yup=False)
    except TypeError:
        bpy.ops.export_scene.gltf(**kwargs)


def _export_fbx(obj: bpy.types.Object, path: Path) -> None:
    _select_only(obj)
    bpy.ops.export_scene.fbx(
        filepath=str(path),
        use_selection=True,
        apply_unit_scale=True,
        bake_space_transform=False,
        add_leaf_bones=False,
        path_mode="COPY",
        embed_textures=True,
    )


def _write_obj(obj: bpy.types.Object, path: Path) -> dict:
    mesh = obj.data
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()

    vertices = [eval_obj.matrix_world @ v.co for v in eval_mesh.vertices]
    faces = []
    for poly in eval_mesh.polygons:
        if len(poly.vertices) == 3:
            faces.append(tuple(poly.vertices))
        else:
            base = poly.vertices[0]
            for i in range(1, len(poly.vertices) - 1):
                faces.append((base, poly.vertices[i], poly.vertices[i + 1]))

    with path.open("w", encoding="utf-8") as f:
        f.write("# Clean zip tie collision/visual proxy OBJ\n")
        f.write(f"# Source object: {obj.name}\n")
        for v in vertices:
            f.write(f"v {v.x:.8f} {v.y:.8f} {v.z:.8f}\n")
        for face in faces:
            a, b, c = (idx + 1 for idx in face)
            f.write(f"f {a} {b} {c}\n")

    eval_obj.to_mesh_clear()
    return {"vertices": len(vertices), "triangles": len(faces)}


def _make_collision_proxy(obj: bpy.types.Object, target_polygons: int) -> bpy.types.Object:
    proxy = obj.copy()
    proxy.data = obj.data.copy()
    proxy.name = "zip_tie_collision_proxy"
    proxy.data.name = "zip_tie_collision_proxy_mesh"
    bpy.context.collection.objects.link(proxy)
    _select_only(proxy)

    current_faces = max(len(proxy.data.polygons), 1)
    ratio = min(1.0, max(0.02, target_polygons / current_faces))
    decimate = proxy.modifiers.new("collision_decimate", "DECIMATE")
    decimate.ratio = ratio
    bpy.ops.object.modifier_apply(modifier=decimate.name)

    triangulate = proxy.modifiers.new("collision_triangulate", "TRIANGULATE")
    bpy.ops.object.modifier_apply(modifier=triangulate.name)
    return proxy


def _look_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _render_preview(obj: bpy.types.Object, path: Path) -> None:
    scene = bpy.context.scene
    available_engines = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
    if "BLENDER_EEVEE_NEXT" in available_engines:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    elif "BLENDER_EEVEE" in available_engines:
        scene.render.engine = "BLENDER_EEVEE"
    else:
        scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 1400
    scene.render.resolution_y = 820
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = 64
    scene.world = bpy.data.worlds.new("zip_tie_world")
    scene.world.color = (0.02, 0.02, 0.025)

    dims = obj.dimensions
    diag = max(math.sqrt(dims.x * dims.x + dims.y * dims.y + dims.z * dims.z), 0.1)

    light_data = bpy.data.lights.new("key_area", type="AREA")
    light_data.energy = 85.0
    light_data.size = diag * 1.6
    light = bpy.data.objects.new("key_area", light_data)
    bpy.context.collection.objects.link(light)
    light.location = (diag * 0.4, -diag * 0.9, diag * 0.75)

    fill_data = bpy.data.lights.new("fill_area", type="AREA")
    fill_data.energy = 8.0
    fill_data.size = diag * 2.0
    fill = bpy.data.objects.new("fill_area", fill_data)
    bpy.context.collection.objects.link(fill)
    fill.location = (-diag * 0.9, diag * 0.8, diag * 0.6)

    cam_data = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(camera)
    camera.location = (diag * 0.32, -diag * 1.25, diag * 0.55)
    _look_at(camera, Vector((0.0, 0.0, 0.0)))
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = max(dims.x, dims.y) * 1.18
    scene.camera = camera

    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "Medium High Contrast"
    except TypeError:
        pass
    scene.view_settings.exposure = -0.55
    scene.view_settings.gamma = 1.0
    scene.render.film_transparent = False
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", type=Path, default=Path("data/runtime/zip_tie"))
    parser.add_argument("--source-fbx", type=Path)
    parser.add_argument("--target-length", type=float, default=0.22)
    parser.add_argument("--collision-target-polygons", type=int, default=3000)
    args = parser.parse_args(_argv_after_double_dash())

    asset_root = args.asset_root.resolve()
    source_fbx = args.source_fbx or asset_root / "source" / "Mama_zipTie_311.fbx"
    texture_dir = asset_root / "textures"
    preview_dir = asset_root / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    if not source_fbx.exists():
        raise FileNotFoundError(source_fbx)

    _clear_scene()
    bpy.ops.import_scene.fbx(filepath=str(source_fbx), use_image_search=True)

    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not mesh_objects:
        raise RuntimeError(f"No mesh objects imported from {source_fbx}")

    before_stats = [_mesh_stats(obj) for obj in mesh_objects]
    selected, reason = _choose_rest_object(mesh_objects)
    selected_source_name = selected.name
    selected_source_mesh_name = selected.data.name

    for obj in list(bpy.context.scene.objects):
        if obj != selected:
            bpy.data.objects.remove(obj, do_unlink=True)

    selected.name = "zip_tie_rest_clean"
    selected.data.name = "zip_tie_rest_clean_mesh"
    _assign_zip_tie_material(selected, texture_dir)
    normalization = _apply_and_normalize(selected, args.target_length)
    _set_origin_to_geometry(selected)

    glb_path = asset_root / "zip_tie_render.glb"
    fbx_path = asset_root / "zip_tie_clean.fbx"
    obj_path = asset_root / "zip_tie_collision.obj"
    preview_path = preview_dir / "zip_tie_render_preview.png"
    report_path = asset_root / "zip_tie_asset_report.json"

    _export_glb(selected, glb_path)
    _export_fbx(selected, fbx_path)
    collision_proxy = _make_collision_proxy(selected, args.collision_target_polygons)
    obj_stats = _write_obj(collision_proxy, obj_path)
    bpy.data.objects.remove(collision_proxy, do_unlink=True)
    _render_preview(selected, preview_path)

    report = {
        "source_fbx": str(source_fbx),
        "mesh_object_count": len(before_stats),
        "imported_mesh_objects": before_stats,
        "selected_object": selected.name,
        "selected_source_object": selected_source_name,
        "selected_source_mesh": selected_source_mesh_name,
        "selected_reason": reason,
        "normalization": normalization,
        "exports": {
            "clean_fbx": str(fbx_path),
            "render_glb": str(glb_path),
            "collision_obj": str(obj_path),
            "preview_png": str(preview_path),
        },
        "collision_obj": obj_stats,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
