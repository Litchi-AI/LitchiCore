"""Runs inside Blender; transforms the audited banana scene without touching it."""
import bpy
import hashlib
import json
from mathutils import Matrix, Vector
import struct
import sys


source, output, qa_path, expected_sha = sys.argv[sys.argv.index("--") + 1:][:4]
with open(source, "rb") as stream:
    source_sha = hashlib.sha256(stream.read()).hexdigest()
if source_sha != expected_sha:
    raise ValueError("source SHA mismatch")
bpy.ops.wm.open_mainfile(filepath=source)
scene = bpy.context.scene
factor = 1.0 / 0.4642478
frames = range(-20, 355)
banana_names = ("xiangjiaopi", "xiangjiaopi.001")
check_names = banana_names + ("Panda.001", "Panda.002", "SHARPA_WAVE_RIG",
                             "SHARPA_WAVE_RIG.001", "Extruded.001")


def mesh_identity(name):
    """Hash source-order topology, base/key vertices, UVs and material slots."""
    mesh = bpy.data.objects[name].data
    digest = hashlib.sha256()
    for vertex in mesh.vertices:
        digest.update(struct.pack("<3f", *vertex.co))
    for polygon in mesh.polygons:
        digest.update(struct.pack("<I", len(polygon.vertices)))
        for vertex_id in polygon.vertices:
            digest.update(struct.pack("<I", vertex_id))
    for loop in mesh.loops:
        digest.update(struct.pack("<I", loop.vertex_index))
    for layer in mesh.uv_layers:
        digest.update(layer.name.encode("utf-8"))
        for uv in layer.data:
            digest.update(struct.pack("<2f", *uv.uv))
    for slot in mesh.materials:
        digest.update((slot.name if slot else "<none>").encode("utf-8"))
    if mesh.shape_keys:
        for key in mesh.shape_keys.key_blocks:
            digest.update(key.name.encode("utf-8"))
            for vertex in key.data:
                digest.update(struct.pack("<3f", *vertex.co))
    return digest.hexdigest()


mesh_identity_before = {name: mesh_identity(name) for name in banana_names}


def sample(name, frame):
    scene.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    obj = bpy.data.objects[name].evaluated_get(dg)
    point = None
    if obj.type == "MESH":
        mesh = obj.to_mesh()
        try:
            if mesh.vertices:
                point = (obj.matrix_world @ mesh.vertices[0].co).copy()
        finally:
            obj.to_mesh_clear()
    source_obj = bpy.data.objects[name]
    keys = source_obj.data.shape_keys if source_obj.type == "MESH" else None
    shape = keys.key_blocks["Key 1"].value if keys and "Key 1" in keys.key_blocks else None
    return obj.matrix_world.translation.copy(), point, shape


before = {name: [sample(name, f) for f in frames] for name in check_names}
banana_world = {name: [] for name in banana_names}
for frame in frames:
    scene.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    for name in banana_names:
        banana_world[name].append(bpy.data.objects[name].evaluated_get(dg).matrix_world.copy())

roots = [obj for obj in scene.objects if obj.parent is None]
root = bpy.data.objects.new("LITCHISIM_METRIC_ROOT", None)
scene.collection.objects.link(root)
for obj in roots:
    obj.parent = root
    obj.matrix_parent_inverse = Matrix.Identity(4)
root.scale = (factor,) * 3
for name in banana_names:
    obj = bpy.data.objects[name]
    obj.constraints.clear()
    obj.animation_data_clear()  # Shape keys animate on their own data-block.
    obj.rotation_mode = "QUATERNION"
    for frame, old_world in zip(frames, banana_world[name]):
        scene.frame_set(frame)
        loc, rot, scale = old_world.decompose()
        obj.location, obj.rotation_quaternion, obj.scale = loc, rot, scale
        for channel in ("location", "rotation_quaternion", "scale"):
            obj.keyframe_insert(data_path=channel, frame=frame, group="metric_baked_world")

max_position_error = {}
max_shape_error = {}
for name in check_names:
    p_error = 0.0
    s_error = 0.0
    for i, frame in enumerate(frames):
        translation, point, shape = sample(name, frame)
        old_translation, old_point, old_shape = before[name][i]
        p_error = max(p_error, *(abs(translation[j] - factor * old_translation[j]) for j in range(3)))
        if point is not None:
            p_error = max(p_error, *(abs(point[j] - factor * old_point[j]) for j in range(3)))
        if shape is not None:
            s_error = max(s_error, abs(shape - old_shape))
    max_position_error[name] = p_error
    if name in banana_names:
        max_shape_error[name] = s_error
mesh_identity_after = {name: mesh_identity(name) for name in banana_names}
if mesh_identity_before != mesh_identity_after:
    raise ValueError("metric conversion changed banana source-order mesh identity")

collisions = bpy.data.collections.get("SHARPA_COLLISION")
collision_count = len(collisions.objects) if collisions else 0
if collisions:
    for obj in collisions.objects:
        obj.hide_render = True
        obj.hide_set(True)


def bounds(names):
    dg = bpy.context.evaluated_depsgraph_get()
    lo = Vector((1e9, 1e9, 1e9))
    hi = Vector((-1e9, -1e9, -1e9))
    for name in names:
        obj = bpy.data.objects[name].evaluated_get(dg)
        mesh = obj.to_mesh()
        try:
            for vertex in mesh.vertices:
                p = obj.matrix_world @ vertex.co
                for axis in range(3):
                    lo[axis] = min(lo[axis], p[axis])
                    hi[axis] = max(hi[axis], p[axis])
        finally:
            obj.to_mesh_clear()
    return lo, hi


def make_camera(name, center, span, offset, lens):
    cam_data = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cam_data)
    scene.collection.objects.link(cam)
    cam.location = center + Vector(offset).normalized() * span
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = lens
    cam_data.clip_start = 0.005
    cam_data.clip_end = 100.0
    return cam


scene.frame_set(0)
overview_names = [obj.name for obj in scene.objects if obj.type == "MESH" and
                  (obj.name in {*banana_names, "Extruded.001"}
                   or obj.name.startswith("Link-")
                   or obj.name.startswith("SHARPA__visual__"))]
scene_lo, scene_hi = bounds(overview_names)
center = (scene_lo + scene_hi) * 0.5
span = max((scene_hi - scene_lo).length, 0.5)
overview = make_camera("MetricOverviewCamera", center, 1.9 * span,
                       (1.4, -1.6, 0.9), 32.0)
peel_lo, peel_hi = bounds(banana_names)
peel_center = (peel_lo + peel_hi) * 0.5
peel_span = max((peel_hi - peel_lo).length, 0.08)
closeup = make_camera("MetricPeelCloseupCamera", peel_center, 2.6 * peel_span,
                      (1.0, -1.2, 0.65), 45.0)
plane_lo, plane_hi = bounds(("Plane",))
overlap = max(0.0, plane_hi.z - peel_lo.z)
scene.camera = overview
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1.0
scene.frame_start, scene.frame_end = -20, 354
scene["litchisim_frame_range"] = [-20, 354]
scene["litchisim_metric_scale_factor"] = factor
scene["litchisim_raw_sha256"] = source_sha
scene.frame_set(0)
bpy.ops.wm.save_as_mainfile(filepath=output)
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = 960
scene.render.resolution_y = 540
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "Standard"
for camera, label in ((overview, "overview"), (closeup, "peel_closeup")):
    scene.camera = camera
    scene.render.filepath = output.removesuffix(".blend") + "_" + label + ".png"
    bpy.ops.render.render(write_still=True)
with open(qa_path, "w", encoding="utf-8") as stream:
    json.dump({"source_sha256": source_sha, "factor": factor, "frame_count": len(frames),
               "max_position_error_m": max_position_error,
               "max_shape_key_error": max_shape_error,
               "banana_mesh_identity": {name: {"before": mesh_identity_before[name],
                                              "after": mesh_identity_after[name]}
                                        for name in banana_names},
               "metric_camera_count": 2,
               "hidden_source_collision_count": collision_count,
               "source_contact_overlap_m": overlap,
               "scene_aabb_m": {"min": list(scene_lo), "max": list(scene_hi)},
               "peel_aabb_m": {"min": list(peel_lo), "max": list(peel_hi)}},
              stream, indent=2)
