"""Blender-side all-frame triangle/triangle hand audit for source-order peel."""
from pathlib import Path
import argparse
import json
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from self_contact_qa import LocalFaceNeighborhood

parser = argparse.ArgumentParser()
parser.add_argument("result_dir", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("roles_path", type=Path)
parser.add_argument("reference_path", type=Path, nargs="?")
parser.add_argument("--self-rest-exclusion-mm", type=float, default=0.)
args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
if args.self_rest_exclusion_mm < 0:
    raise ValueError("self-contact rest exclusion must be nonnegative")
result_dir = args.result_dir
output = args.output
roles_path = args.roles_path
reference_path = args.reference_path
arrays = np.load(reference_path if reference_path else result_dir / "banana_result.npz")
peel_track = arrays["peel_world"] if reference_path else arrays["peel_world_m"]
roles = json.loads(roles_path.read_text(encoding="utf-8"))
peel = bpy.data.objects["xiangjiaopi.001"]
peel.data.calc_loop_triangles()
faces = [tuple(p.vertices) for p in peel.data.loop_triangles]
if len(faces) != 2884 or any(len(f) != 3 for f in faces):
    raise ValueError("candidate contact audit requires original 2884 peel triangles")
root = set(roles["root_ids"])
face_sets = [set(face) for face in faces]
local_faces = (LocalFaceNeighborhood(peel_track[0], np.asarray(faces),
                                     radius_m=args.self_rest_exclusion_mm/1000.)
               if args.self_rest_exclusion_mm > 0 and reference_path is None else None)
root_faces = {i for i, face in enumerate(faces) if set(face) <= root}
hands = [obj for obj in bpy.data.objects if obj.type == "MESH"
         and obj.name.startswith("SHARPA__visual__") and not obj.hide_render]

def mesh_at(obj, graph):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        vertices = [evaluated.matrix_world @ vertex.co for vertex in mesh.vertices]
        triangles = [tuple(triangle.vertices) for triangle in mesh.loop_triangles]
        lo = [min(v[axis] for v in vertices) for axis in range(3)]
        hi = [max(v[axis] for v in vertices) for axis in range(3)]
        return vertices, triangles, lo, hi
    finally:
        evaluated.to_mesh_clear()

def touch(a, b):
    return all(a[0][k] <= b[1][k] and b[0][k] <= a[1][k] for k in range(3))

records = {}
for sample_index, frame_value in enumerate(arrays["frames"]):
    frame = int(frame_value)
    bpy.context.scene.frame_set(frame)
    graph = bpy.context.evaluated_depsgraph_get()
    vertices = peel_track[sample_index]
    box = (vertices.min(axis=0), vertices.max(axis=0))
    peel_bvh = BVHTree.FromPolygons(vertices.tolist(), faces, all_triangles=True)
    self_pairs = (set() if reference_path else
                  {(a, b) for a, b in peel_bvh.overlap(peel_bvh)
                   if a < b and face_sets[a].isdisjoint(face_sets[b])})
    nonlocal_pairs = (self_pairs if local_faces is None else
                      {pair for pair in self_pairs
                       if not local_faces.is_local(*pair)})
    union = set()
    overlaps = []
    for hand in hands:
        hand_vertices, hand_faces, lo, hi = mesh_at(hand, graph)
        if not touch(box, (lo, hi)):
            continue
        hand_bvh = BVHTree.FromPolygons(hand_vertices, hand_faces, all_triangles=True)
        pairs = peel_bvh.overlap(hand_bvh)
        touched = {pair[0] for pair in pairs}
        union.update(touched)
        if touched:
            overlaps.append({"name": hand.name, "peel_faces": len(touched),
                             "triangle_pairs": len(pairs),
                             "pinned_root_faces": len(touched & root_faces)})
    records[str(frame)] = {"intersecting_peel_faces": len(union),
                           "pinned_root_faces": len(union & root_faces),
                           "nonadjacent_self_intersection_pairs": len(self_pairs),
                           "nonlocal_self_intersection_pairs": len(nonlocal_pairs),
                           "self_rest_exclusion_mm": args.self_rest_exclusion_mm,
                           "links": overlaps}
    if sample_index % 25 == 0 or sample_index == len(arrays["frames"])-1:
        print("CONTACT", frame, len(union), len(union & root_faces),
              len(nonlocal_pairs), flush=True)
output.write_text(json.dumps(records, indent=2))
