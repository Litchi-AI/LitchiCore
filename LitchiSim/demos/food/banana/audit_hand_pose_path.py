"""Audit every proposed hand-path frame against a fixed physical peel result.

Run inside the uncorrected metric Blender scene. This is a trajectory preflight;
the coupled simulation must be repeated after the path is baked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_hand_pose import INDEX_TIP, JOINT_NAMES, THUMB_TIP, evaluated_mesh


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--subframes-per-frame", type=int, default=1,
                        help="Also audit prescribed hand and linearly sampled peel between frames")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.subframes_per_frame < 1:
        raise ValueError("subframes per frame must be positive")
    data = np.load(args.result)
    path = json.loads(args.path.read_text())
    if tuple(path["joints"]) != JOINT_NAMES:
        raise ValueError("hand path uses a different joint order")
    at = np.asarray([row["frame"] for row in path["keyframes"]], dtype=int)
    values = np.asarray([row["offsets"] for row in path["keyframes"]], dtype=float)
    if (values.shape != (len(at), 14) or np.any(np.diff(at) <= 0)
            or not np.isfinite(values).all()):
        raise ValueError("hand path must contain ordered finite 14-value offsets")
    roles = json.loads(args.roles.read_text())
    peel_obj = bpy.data.objects["xiangjiaopi.001"]
    peel_obj.data.calc_loop_triangles()
    peel_faces = [tuple(face.vertices) for face in peel_obj.data.loop_triangles]
    root_faces = {index for index, face in enumerate(peel_faces)
                  if set(face) <= set(roles["root_ids"])}
    body_obj = bpy.data.objects["xiangjiaopi"]
    body_obj.data.calc_loop_triangles()
    body_faces = [tuple(face.vertices) for face in body_obj.data.loop_triangles]
    rig = bpy.data.objects["SHARPA_WAVE_RIG"]
    palm = rig.pose.bones["left_hand_C_MC"]
    joints = [rig.pose.bones[name] for name in JOINT_NAMES]
    all_hands = [obj for obj in bpy.data.objects if obj.type == "MESH"
                 and obj.name.startswith("SHARPA__visual__")
                 and not obj.hide_render]
    moving_names = {obj.name for obj in all_hands
                    if any(mod.type == "ARMATURE" and mod.object == rig
                           for mod in obj.modifiers)}
    if INDEX_TIP not in moving_names or THUMB_TIP not in moving_names:
        raise ValueError("active fingertips are absent from moving hand")
    records = {}
    frame_values = np.asarray(data["frames"], dtype=int)
    if np.any(np.diff(frame_values) != 1):
        raise ValueError("subframe audit needs contiguous physical result frames")
    samples = [(index, sub / args.subframes_per_frame)
               for index in range(len(frame_values))
               for sub in range(args.subframes_per_frame)
               if sub == 0 or index + 1 < len(frame_values)]
    for index, fraction in samples:
        frame = int(frame_values[index])
        instant = frame + fraction
        if ((args.start_frame is not None and instant < args.start_frame)
                or (args.end_frame is not None and instant > args.end_frame)):
            continue
        bpy.context.scene.frame_set(frame, subframe=fraction)
        peel = np.asarray(data["peel_world_m"][index])
        body = np.asarray(data["body_world_m"][index])
        if fraction:
            peel = (1-fraction)*peel + fraction*data["peel_world_m"][index+1]
            body = (1-fraction)*body + fraction*data["body_world_m"][index+1]
        peel_tree = BVHTree.FromPolygons(peel.tolist(), peel_faces,
                                         all_triangles=True)
        body_tree = BVHTree.FromPolygons(body.tolist(), body_faces,
                                         all_triangles=True)
        peel_lo, peel_hi = peel.min(axis=0), peel.max(axis=0)
        body_lo, body_hi = body.min(axis=0), body.max(axis=0)
        tab = peel[roles["tab_ids"]]
        kd = KDTree(len(tab))
        for tab_index, point in enumerate(tab):
            kd.insert(point, tab_index)
        kd.balance()
        original_palm = palm.matrix.copy()
        original_joints = [bone.rotation_euler.z for bone in joints]
        x = np.asarray([np.interp(instant, at, values[:, column])
                        for column in range(values.shape[1])])
        shift = rig.matrix_world.inverted().to_3x3() @ Vector(x[:3])
        palm.matrix = (Matrix.Translation(shift) @ original_palm
                       @ Euler(x[3:6], "XYZ").to_matrix().to_4x4())
        for bone, base, delta in zip(joints, original_joints, x[6:]):
            bone.rotation_euler.z = float(base + delta)
        bpy.context.view_layer.update()
        touched = set()
        body_touched = set()
        links = {}
        gaps = {}
        for obj in all_hands:
            vertices, faces = evaluated_mesh(obj)
            if obj.name in (INDEX_TIP, THUMB_TIP):
                gaps["index" if obj.name == INDEX_TIP else "thumb"] = min(
                    kd.find(vertex)[2] for vertex in vertices)
            xyz = np.asarray(vertices)
            near_peel = not (np.any(xyz.min(axis=0) > peel_hi)
                             or np.any(xyz.max(axis=0) < peel_lo))
            near_body = (obj.name in moving_names
                         and not (np.any(xyz.min(axis=0) > body_hi)
                                  or np.any(xyz.max(axis=0) < body_lo)))
            if not near_peel and not near_body:
                continue
            mesh_tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
            if near_peel:
                hit = {a for a, _ in peel_tree.overlap(mesh_tree)}
                touched.update(hit)
                if hit:
                    links[obj.name] = {"peel_faces": len(hit), "body_faces": 0}
            if near_body:
                hit = {a for a, _ in body_tree.overlap(mesh_tree)}
                body_touched.update(hit)
                if hit:
                    links.setdefault(obj.name, {"peel_faces": 0, "body_faces": 0})
                    links[obj.name]["body_faces"] = len(hit)
        records[f"{instant:g}"] = {
            "intersecting_peel_faces": len(touched),
            "intersecting_pinned_root_faces": len(touched & root_faces),
            "intersecting_active_hand_body_faces": len(body_touched),
            "tip_gap_m": gaps, "links": links, "offsets": x.tolist(),
        }
        palm.matrix = original_palm
        for bone, base in zip(joints, original_joints):
            bone.rotation_euler.z = float(base)
        bpy.context.view_layer.update()
        if (fraction == 0 and frame % 10 == 0) or touched or body_touched:
            print("PATH_AUDIT", f"{instant:g}", len(touched), len(body_touched), flush=True)
    args.output.write_text(json.dumps(records, indent=2))
    print("PATH_SUMMARY", len(records),
          "peel_cross_frames", sum(bool(row["intersecting_peel_faces"])
                                   for row in records.values()),
          "body_cross_frames", sum(bool(row["intersecting_active_hand_body_faces"])
                                   for row in records.values()), flush=True)


if __name__ == "__main__":
    main()
