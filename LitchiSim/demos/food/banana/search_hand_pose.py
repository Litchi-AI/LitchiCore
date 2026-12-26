"""Search one collision-free right-hand pose against a simulated peel frame.

Run inside Blender with the corresponding metric scene open::

    blender -b contact_scene.blend --python search_hand_pose.py -- \
      --result banana_result.npz --frame 205 --pinch --output pose_205.json

This is a feasibility tool, not a replacement for a continuous hand-path audit
or a coupled re-solve. Offsets are in world metres and bone radians.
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


JOINT_NAMES = (
    "left_index_MCP_VL", "left_index_PP", "left_thumb_MC", "left_thumb_DP",
    "left_middle_MCP_VL", "left_middle_PP", "left_ring_MCP_VL", "left_ring_PP",
)
INDEX_TIP = "SHARPA__visual__left_index_DP__left_index_elastomer_visual"
THUMB_TIP = "SHARPA__visual__left_thumb_DP__left_thumb_DP__geom_2"
LOWER = np.array([-.030, -.030, -.030, -.40, -.40, -.40, -.40, -.075,
                  -.25, -.45, -.60, -.30, -.60, -.30])
UPPER = np.array([.030, .030, .030, .40, .40, .40, .45, .40,
                  .35, .25, .40, .30, .40, .30])


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--seed-pose", type=Path)
    parser.add_argument("--reference-path", type=Path,
                        help="Prefer a nearby pose from this path while clearing collisions")
    parser.add_argument("--pinch", action="store_true")
    parser.add_argument("--thumb-contact", action="store_true")
    parser.add_argument("--min-thumb-gap-mm", type=float, default=0.,
                        help="Retract the thumb this far from the peel tab")
    parser.add_argument("--generations", type=int, default=25)
    parser.add_argument("--population", type=int, default=48)
    parser.add_argument("--mutation-scale", type=float, default=1.,
                        help="Scale the local pose perturbations; use below 1 for refinement")
    parser.add_argument("--max-pinch-reach-mm", type=float,
                        help="Maximum root-to-fingertip pinch midpoint distance")
    return parser.parse_args(argv)


def evaluated_mesh(obj):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        return ([evaluated.matrix_world @ vertex.co for vertex in mesh.vertices],
                [tuple(tri.vertices) for tri in mesh.loop_triangles])
    finally:
        evaluated.to_mesh_clear()


def main() -> None:
    args = parse_args()
    if args.pinch and args.thumb_contact:
        raise ValueError("choose pinch or thumb-contact target")
    if args.min_thumb_gap_mm < 0 or (args.min_thumb_gap_mm > 4 and
                                     (args.thumb_contact or args.pinch)):
        raise ValueError("thumb retreat conflicts with requested grasp")
    if (args.generations < 1 or args.population < 4 or args.output.exists()
            or not np.isfinite(args.mutation_scale) or args.mutation_scale <= 0):
        raise ValueError("need positive search budget and a fresh output path")
    if (args.max_pinch_reach_mm is not None and
            (not np.isfinite(args.max_pinch_reach_mm) or args.max_pinch_reach_mm <= 0)):
        raise ValueError("pinch reach limit must be positive millimetres")
    reference = None
    if args.reference_path is not None:
        proposal = json.loads(args.reference_path.read_text())
        keyframes = proposal["keyframes"]
        at = np.asarray([row["frame"] for row in keyframes], dtype=int)
        values = np.asarray([row["offsets"] for row in keyframes], dtype=float)
        if (values.shape != (len(at), 14) or np.any(np.diff(at) <= 0)
                or not np.isfinite(values).all()):
            raise ValueError("invalid reference path")
        reference = np.asarray([np.interp(args.frame, at, values[:, column])
                                for column in range(14)])
    data = np.load(args.result)
    matching = np.flatnonzero(data["frames"] == args.frame)
    if len(matching) != 1:
        raise ValueError("requested frame is absent from physical result")
    bpy.context.scene.frame_set(args.frame)
    peel_obj = bpy.data.objects["xiangjiaopi.001"]
    peel_obj.data.calc_loop_triangles()
    peel_faces = [tuple(face.vertices) for face in peel_obj.data.loop_triangles]
    peel = data["peel_world_m"][matching[0]]
    peel_tree = BVHTree.FromPolygons(peel.tolist(), peel_faces, all_triangles=True)
    peel_lo, peel_hi = peel.min(axis=0), peel.max(axis=0)
    body_obj = bpy.data.objects["xiangjiaopi"]
    body_obj.data.calc_loop_triangles()
    body_faces = [tuple(face.vertices) for face in body_obj.data.loop_triangles]
    body = data["body_world_m"][matching[0]]
    body_tree = BVHTree.FromPolygons(body.tolist(), body_faces, all_triangles=True)
    body_lo, body_hi = body.min(axis=0), body.max(axis=0)
    roles = json.loads(args.roles.read_text())
    tab = peel[roles["tab_ids"]]
    root_center = peel[roles["root_ids"]].mean(axis=0)
    tab_tree = KDTree(len(tab))
    for index, point in enumerate(tab):
        tab_tree.insert(point, index)
    tab_tree.balance()

    rig = bpy.data.objects["SHARPA_WAVE_RIG"]
    palm = rig.pose.bones["left_hand_C_MC"]
    palm_base = palm.matrix.copy()
    joints = [rig.pose.bones[name] for name in JOINT_NAMES]
    joint_base = np.array([bone.rotation_euler.z for bone in joints])
    to_rig = rig.matrix_world.inverted().to_3x3()
    # Blender truncates long duplicate names, so a .001 suffix is unreliable.
    # Select by the evaluated armature target instead. Every moving link is
    # audited, including middle and ring fingers.
    hands = [obj for obj in bpy.data.objects if obj.type == "MESH"
             and obj.name.startswith("SHARPA__visual__")
             and not obj.hide_render
             and any(mod.type == "ARMATURE" and mod.object == rig
                     for mod in obj.modifiers)]
    tips = {INDEX_TIP, THUMB_TIP}
    if not tips <= {obj.name for obj in hands}:
        raise ValueError("moving-hand fingertip visual meshes are missing")

    def measure(x):
        shift = to_rig @ Vector(x[:3])
        palm.matrix = Matrix.Translation(shift) @ palm_base @ Euler(
            x[3:6], "XYZ").to_matrix().to_4x4()
        for bone, delta, initial in zip(joints, x[6:], joint_base):
            bone.rotation_euler.z = float(initial + delta)
        bpy.context.view_layer.update()
        touched = set()
        touched_body = set()
        gap = {"index": float("inf"), "thumb": float("inf")}
        tip_point = {}
        tab_to_tip = {}
        links = {}
        for obj in hands:
            vertices, faces = evaluated_mesh(obj)
            if obj.name in tips:
                label = "index" if obj.name == INDEX_TIP else "thumb"
                nearest = min(vertices, key=lambda vertex: tab_tree.find(vertex)[2])
                gap[label] = tab_tree.find(nearest)[2]
                tip_point[label] = np.asarray(nearest)
                tip_tree = KDTree(len(vertices))
                for vertex_id, vertex in enumerate(vertices):
                    tip_tree.insert(vertex, vertex_id)
                tip_tree.balance()
                tab_to_tip[label] = np.array([tip_tree.find(vertex)[2] for vertex in tab])
            xyz = np.asarray(vertices)
            near_peel = not (np.any(xyz.min(axis=0) > peel_hi)
                             or np.any(xyz.max(axis=0) < peel_lo))
            near_body = not (np.any(xyz.min(axis=0) > body_hi)
                             or np.any(xyz.max(axis=0) < body_lo))
            if not near_peel and not near_body:
                continue
            hand_tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
            if near_peel:
                faces_hit = {a for a, _ in peel_tree.overlap(hand_tree)}
                if faces_hit:
                    links[obj.name] = {"peel": len(faces_hit), "body": 0}
                    touched.update(faces_hit)
            if near_body:
                body_faces_hit = {a for a, _ in body_tree.overlap(hand_tree)}
                if body_faces_hit:
                    links.setdefault(obj.name, {"peel": 0, "body": 0})
                    links[obj.name]["body"] = len(body_faces_hit)
                    touched_body.update(body_faces_hit)
        gap_penalty = 0.
        shared_patch_gap_m = float(np.min(np.maximum(
            tab_to_tip["index"], tab_to_tip["thumb"])))
        if args.thumb_contact:
            gap_penalty += max(0., gap["thumb"] * 1000 - 4.)
        if args.pinch:
            gap_penalty += max(0., shared_patch_gap_m * 1000 - 4.)
        if args.min_thumb_gap_mm:
            gap_penalty += max(0., args.min_thumb_gap_mm - gap["thumb"] * 1000)
        pinch_reach_m = float(np.linalg.norm(
            .5*(tip_point["index"]+tip_point["thumb"])-root_center))
        if args.max_pinch_reach_mm is not None:
            gap_penalty += 40. * max(0., pinch_reach_m*1000-args.max_pinch_reach_mm)
        regularization = .025 * np.linalg.norm(x[:3] * 1000) + .2 * np.linalg.norm(x[3:])
        if reference is not None:
            regularization += (.10 * np.linalg.norm((x[:3] - reference[:3]) * 1000)
                               + .5 * np.linalg.norm(x[3:] - reference[3:]))
        score = 1000. * (len(touched) + len(touched_body)) + 25. * gap_penalty + regularization
        return (score, len(touched), len(touched_body), links, gap,
                pinch_reach_m, shared_patch_gap_m)

    rng = np.random.default_rng(args.frame)
    seeds = [np.zeros(14)]
    if reference is not None:
        seeds.append(reference)
    if args.seed_pose is not None:
        saved = json.loads(args.seed_pose.read_text())
        choices = saved if isinstance(saved, list) else saved.get("candidates", [saved])
        seeds.extend(np.asarray(item.get("offsets", item.get("variables")),
                                dtype=float) for item in choices[:15])
    population = []
    for x in seeds:
        x = np.clip(x, LOWER, UPPER)
        population.append((measure(x), x.copy()))
    for generation in range(args.generations):
        population.sort(key=lambda row: row[0][0])
        elite = population[:min(15, len(population))]
        scale = max(.03, .25 * (1 - generation / args.generations))
        new = []
        for _ in range(args.population):
            parent = elite[int(rng.integers(len(elite)))][1]
            x = np.clip(parent + rng.normal(size=14) * (UPPER - LOWER)
                        * scale * .25 * args.mutation_scale, LOWER, UPPER)
            new.append((measure(x), x.copy()))
        population = elite + new
        best = min(population, key=lambda row: row[0][0])
        print("POSE_SEARCH", args.frame, generation, "score", best[0][0],
              "cross", (best[0][1], best[0][2]), "gap_mm",
              {name: round(value * 1000, 2) for name, value in best[0][4].items()},
              "pinch_reach_mm", round(best[0][5]*1000, 2),
              "shared_patch_gap_mm", round(best[0][6]*1000, 2),
              flush=True)

    population.sort(key=lambda row: row[0][0])
    palm.matrix = palm_base
    for bone, initial in zip(joints, joint_base):
        bone.rotation_euler.z = float(initial)
    bpy.context.view_layer.update()
    report = {
        "result": str(args.result.resolve()), "frame": args.frame,
        "scene": bpy.data.filepath, "pinch": args.pinch,
        "thumb_contact": args.thumb_contact,
        "min_thumb_gap_mm": args.min_thumb_gap_mm, "joints": JOINT_NAMES,
        "candidates": [
            {"score": float(values[0]), "crossing_peel_faces": int(values[1]),
             "crossing_body_faces": int(values[2]),
             "links": values[3], "tip_gap_m": values[4],
             "pinch_root_reach_m": values[5],
             "shared_patch_gap_m": values[6], "offsets": x.tolist()}
            for values, x in population[:25]
        ],
    }
    args.output.write_text(json.dumps(report, indent=2))
    print("POSE_RESULT", str(args.output), json.dumps(report["candidates"][0]), flush=True)


if __name__ == "__main__":
    main()
