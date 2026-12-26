"""Blender worker: export a quality-controlled decimated peel and source UVs."""
from __future__ import annotations

from pathlib import Path
import sys

import bpy
import numpy as np


def main() -> None:
    arguments = sys.argv[sys.argv.index("--")+1:]
    output_path = Path(arguments[0]).resolve()
    ratio = float(arguments[1])
    if output_path.exists():
        raise FileExistsError(output_path)
    if not 0 < ratio < 1:
        raise ValueError("physics mesh decimation ratio must lie in (0, 1)")
    bpy.context.scene.frame_set(-20)
    source = bpy.data.objects["xiangjiaopi.001"]
    if source.type != "MESH":
        raise TypeError("the reviewed banana peel must be a mesh")
    mesh = source.data
    mesh.calc_loop_triangles()
    layer = mesh.uv_layers.active
    if layer is None:
        raise ValueError("the reviewed banana peel must carry source UVs")
    source_uv = np.asarray([[tuple(layer.data[index].uv) for index in triangle.loops]
                            for triangle in mesh.loop_triangles], dtype=np.float64)
    source_faces = np.asarray([tuple(triangle.vertices) for triangle in mesh.loop_triangles],
                              dtype=np.int32)
    source_world = np.asarray([tuple(source.matrix_world @ vertex.co)
                               for vertex in mesh.vertices], dtype=np.float64)
    coarse_mesh = bpy.data.meshes.new("PeelPhysicsMesh")
    coarse_mesh.from_pydata(source_world.tolist(), [], source_faces.tolist())
    coarse_mesh.update()
    coarse_object = bpy.data.objects.new("PeelPhysicsMesh", coarse_mesh)
    bpy.context.scene.collection.objects.link(coarse_object)
    modifier = coarse_object.modifiers.new("CoarsenForBending", "DECIMATE")
    modifier.decimate_type = "COLLAPSE"
    modifier.ratio = ratio
    modifier.use_collapse_triangulate = True
    evaluated = coarse_object.evaluated_get(bpy.context.evaluated_depsgraph_get())
    result = evaluated.to_mesh()
    try:
        result.calc_loop_triangles()
        coarse_vertices = np.asarray([tuple(evaluated.matrix_world @ vertex.co)
                                      for vertex in result.vertices], dtype=np.float64)
        coarse_faces = np.asarray([tuple(triangle.vertices)
                                   for triangle in result.loop_triangles], dtype=np.int32)
    finally:
        evaluated.to_mesh_clear()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, source_world=source_world,
                        source_faces=source_faces, source_uv=source_uv,
                        coarse_vertices=coarse_vertices, coarse_faces=coarse_faces)
    print("PHYSICS_MESH", len(coarse_vertices), len(coarse_faces), output_path, flush=True)


if __name__ == "__main__":
    main()
