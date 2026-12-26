"""Small Blender mesh and MDD helpers shared by the tea stages."""
import struct

import bpy
import numpy as np

from config import FPS


def authored_frame(scene, frame, subframe=0):
    scene.frame_set(int(frame), subframe=subframe)
    # Authored keys can re-enable unrelated live cloth on later frames.
    for obj in scene.objects:
        for mod in obj.modifiers:
            if mod.type == "CLOTH":
                mod.show_viewport = False


def mesh_sample(obj):
    # Hidden objects otherwise evaluate only their control mesh in Blender.
    hidden = obj.hide_viewport
    if hidden:
        obj.hide_viewport = False
        bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ev.to_mesh()
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    faces = [list(p.vertices) for p in mesh.polygons]
    mesh.calc_loop_triangles()
    tri = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype=np.int32)
    matrix = np.array(ev.matrix_world)
    ev.to_mesh_clear()
    if hidden:
        obj.hide_viewport = True
    return co.reshape(-1, 3), faces, tri, matrix


def world_sample(obj):
    q, faces, tri, matrix = mesh_sample(obj)
    return q @ matrix[:3, :3].T + matrix[:3, 3], faces, tri, matrix


def write_mdd(path, coordinates):
    q = np.asarray(coordinates, np.float32)
    if q.ndim != 3 or q.shape[2] != 3 or not np.isfinite(q).all():
        raise ValueError("Invalid MDD coordinates")
    with path.open("wb") as stream:
        stream.write(struct.pack(">ii", len(q), q.shape[1]))
        stream.write((np.arange(len(q)) / FPS).astype(">f4").tobytes())
        stream.write(q.astype(">f4").tobytes())


def read_mdd(path):
    with path.open("rb") as stream:
        count, vertices = struct.unpack(">ii", stream.read(8))
        stream.read(count * 4)
        return np.frombuffer(stream.read(), dtype=">f4").reshape(count, vertices, 3).astype(np.float32)


def new_mesh(scene, name, q, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(q).tolist(), [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def mesh_cache(obj, path, start):
    mod = obj.modifiers.new("Prescribed motion", "MESH_CACHE")
    mod.cache_format = "MDD"
    mod.filepath = str(path)
    mod.frame_start = start
    mod.forward_axis = "POS_Y"
    mod.up_axis = "POS_Z"
    mod.interpolation = "LINEAR"
    return mod


def smooth(x):
    x = np.clip(x, 0, 1)
    return x**3 * (10 + x * (-15 + 6 * x))


def hand(obj):
    parent = obj.parent
    while parent:
        if parent.name in {"metarig.001", "metarig.002"}:
            return obj.type == "MESH" and not obj.hide_render
        parent = parent.parent
    return False


def capture(scene, target, frames, include_hands=True):
    """Capture authored surfaces before entering an isolated physics scene."""
    authored_frame(scene, frames[0])
    candidates = [scene.objects[n] for n in ("Kitchen_1 _005", "Kitchen_1 _005.002")]
    if "TimberTop.001" in scene.objects:
        candidates.append(scene.objects["TimberTop.001"])
    if include_hands:
        candidates += [o for o in scene.objects if hand(o)]
    tracks, shapes, matrices = {}, [], []
    for frame in frames:
        authored_frame(scene, frame)
        q, faces, tri, matrix = world_sample(target)
        shapes.append(q)
        matrices.append(matrix)
        low, high = q.min(0) - 2, q.max(0) + 2
        for obj in candidates:
            ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            if obj.name not in tracks:
                from mathutils import Vector
                box = np.array([ev.matrix_world @ Vector(p) for p in ev.bound_box])
                if obj.name not in {"Kitchen_1 _005", "Kitchen_1 _005.002"} and not (
                    np.all(box.max(0) >= low) and np.all(box.min(0) <= high)
                ):
                    continue
                tracks[obj.name] = dict(start=int(frame), q=[], faces=None)
            row = tracks[obj.name]
            cq, cf, _, _ = world_sample(obj)
            row["q"].append(cq)
            row["faces"] = cf
        if int(frame) % 25 == 0:
            print("CAPTURE", target.name, int(frame), flush=True)
    return np.array(shapes), faces, tri, np.array(matrices), tracks
