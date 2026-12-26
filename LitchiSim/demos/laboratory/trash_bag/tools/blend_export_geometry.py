"""Blender worker: the trash-bag shot's geometry the simulation and its scores need, as one npz.

- colliders in world coordinates at frame 1: the bin (TB_bin), the contents proxy the Blender cloth collided with
  (TB_contents) and the visible contents (paper balls, carton);
- the Blender bag (TB_bag): triangles, film coordinates (s_arc around, h_arc up), object-to-world matrix, and
  ``bag:start``, its world positions at frame 1 from its PC2 mesh cache (the simulation starts there).

The shot's linked set and caches must resolve; missing files are listed and the export stops.

    blender --background SHOT.blend --python tools/blend_export_geometry.py -- --output shot_geometry.npz
"""
import argparse
from pathlib import Path
import sys

import bpy
import numpy as np

COLLIDERS = ["TB_bin", "TB_contents", "TB_contents_carton"] + [f"TB_contents_paper_{k}" for k in range(1, 5)]


def missing_dependencies():
    paths = [lib.filepath for lib in bpy.data.libraries]
    paths += [im.filepath for im in bpy.data.images if im.source == "FILE" and not im.packed_file and im.users]
    paths += [m.filepath for o in bpy.data.objects for m in o.modifiers if m.type == "MESH_CACHE"]
    return sorted({bpy.path.abspath(p) for p in paths if p and not Path(bpy.path.abspath(p)).is_file()})


def world_mesh(name, frame):
    bpy.context.scene.frame_set(frame)
    obj = bpy.data.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = obj.to_mesh()
    mesh.calc_loop_triangles()
    m = np.array(obj.matrix_world)
    v = np.array([vert.co for vert in mesh.vertices], dtype=np.float64) @ m[:3, :3].T + m[:3, 3]
    t = np.array([tri.vertices for tri in mesh.loop_triangles], dtype=np.int32)
    obj.to_mesh_clear()
    return v.astype(np.float32), t


def cache_frame(bag, frame):
    """The bag's PC2 cache at a scene frame, in object coordinates (the cache overwrites the mesh)."""
    caches = [m for m in bag.modifiers if m.type == "MESH_CACHE"]
    if len(caches) != 1 or caches[0].cache_format != "PC2":
        raise ValueError("TB_bag must carry one PC2 mesh cache")
    cache = caches[0]
    if (cache.time_mode, cache.play_mode, cache.deform_mode) != ("FRAME", "SCENE", "OVERWRITE") \
            or (cache.forward_axis, cache.up_axis) != ("POS_Y", "POS_Z") or cache.factor != 1.0:
        raise ValueError("TB_bag's mesh cache must play scene frames unscaled, overwriting, with Blender's axes")
    with open(bpy.path.abspath(cache.filepath), "rb") as fh:
        head = fh.read(32)
        n_pts = int(np.frombuffer(head[16:20], "<i4")[0])
        n_samples = int(np.frombuffer(head[28:32], "<i4")[0])
        index = int(round((frame - cache.frame_start) * cache.frame_scale))
        if not 0 <= index < n_samples or n_pts != len(bag.data.vertices):
            raise ValueError(f"TB_bag's cache has no sample for frame {frame} on its {len(bag.data.vertices)} vertices")
        fh.seek(32 + index * n_pts * 12)
        return np.frombuffer(fh.read(n_pts * 12), dtype="<f4").reshape(n_pts, 3).astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    missing = missing_dependencies()
    if missing:
        raise FileNotFoundError("the shot's dependencies do not resolve:\n  " + "\n  ".join(missing))
    arrays = {}
    for name in COLLIDERS:
        arrays[f"{name}@1:v"], arrays[f"{name}@1:t"] = world_mesh(name, 1)
    bag = bpy.data.objects["TB_bag"]
    mesh = bag.data
    mesh.calc_loop_triangles()
    m = np.array(bag.matrix_world, dtype=np.float64)
    arrays["bag:t"] = np.array([tri.vertices for tri in mesh.loop_triangles], dtype=np.int32)
    arrays["bag:matrix_world"] = m
    for name in ("s_arc", "h_arc"):
        arrays[f"bag:{name}"] = np.array([d.value for d in mesh.attributes[name].data], dtype=np.float32)
    arrays["bag:start"] = cache_frame(bag, 1) @ m[:3, :3].T + m[:3, 3]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print("wrote", args.output, {k: v.shape for k, v in arrays.items() if k.startswith("bag") or "@1:" in k}, flush=True)


if __name__ == "__main__":
    main()
