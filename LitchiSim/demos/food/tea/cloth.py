"""Native Blender cloth on sampled release-scene hand, pot and lid surfaces.

Adapted from tea_continuous_sim's simulate_cloth.py / rework3/simulate_B.py
and compose.py (LitchiSim research scripts, 2026-10-09/10).
"""
import bpy
import bmesh
import numpy as np

from common import authored_frame, capture, mesh_cache, new_mesh, read_mdd, smooth, world_sample, write_mdd
from config import CLOTH, COLLISION_DISTANCE, FPS, ORIGIN, PRESS, SCALE, SELF_DISTANCE


def hull_faces(q):
    """Keep source vertex IDs while simplifying each hand segment's surface."""
    bm = bmesh.new()
    for p in q:
        bm.verts.new(p)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    bmesh.ops.convex_hull(bm, input=list(bm.verts), use_existing_faces=False)
    faces = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    return faces


def solve(scene, target, start, end, output, label, pinned=False, press=False):
    frames = np.arange(start, end + 1)
    reference, faces, _, matrices, tracks = capture(scene, target, frames)
    origin = np.array(ORIGIN)
    sim = bpy.data.scenes.new("Tea cloth " + label)
    bpy.context.window.scene = sim
    sim.render.fps = FPS
    sim.frame_start, sim.frame_end = start, end
    sim.use_gravity = True
    sim.gravity = (0, 0, -9.81)
    obj = new_mesh(sim, "Cloth", (reference[0] - origin) * SCALE, faces)
    if pinned:
        path = output / (label + "_pins.mdd")
        write_mdd(path, (reference - origin) * SCALE)
        mesh_cache(obj, path, start)
    mod = obj.modifiers.new("Native cloth", "CLOTH")
    settings = mod.settings
    for key, value in (PRESS if press else CLOTH).items():
        setattr(settings, key, value)
    settings.effector_weights.all = 0
    settings.effector_weights.gravity = 1
    if pinned:
        # Follow the released cuff's material coordinates; free cloth is solved.
        group = obj.vertex_groups.new(name="Authored cuff targets")
        z = reference[0, :, 2]
        ids = np.flatnonzero(z >= np.percentile(z, 95))
        group.add(ids.tolist(), 1, "REPLACE")
        settings.vertex_group_mass = group.name
        settings.pin_stiffness = 1
    collision = mod.collision_settings
    collision.use_collision = True
    collision.collision_quality = 12 if press else 8
    collision.distance_min = COLLISION_DISTANCE * SCALE
    collision.use_self_collision = press
    collision.self_distance_min = SELF_DISTANCE * SCALE
    collision.self_friction = 3
    for name, row in tracks.items():
        q = (np.array(row["q"]) - origin) * SCALE
        faces = hull_faces(q[0]) if name.startswith("Dungeon_Hestia") else row["faces"]
        collider = new_mesh(sim, name, q[0], faces)
        path = output / (label + "_collider_%03d.mdd" % len(sim.objects))
        write_mdd(path, q)
        mesh_cache(collider, path, row["start"])
        collider.modifiers.new("Surface collision", "COLLISION")
        collider.collision.thickness_outer = COLLISION_DISTANCE * SCALE
        collider.collision.thickness_inner = COLLISION_DISTANCE * SCALE
        collider.collision.cloth_friction = 0.5 if press else 1
        if row["start"] > start:
            for frame, enabled in [(start, False), (row["start"], True)]:
                collider.collision.use = enabled
                collider.collision.keyframe_insert("use", frame=frame)
    cache = mod.point_cache
    cache.frame_start, cache.frame_end = start, end
    cache.use_disk_cache = False
    positions = []
    print("CLOTH_START", label, "frames", len(frames), "colliders", len(tracks), flush=True)
    for frame in frames:
        sim.frame_set(int(frame))
        q, _, _, _ = world_sample(obj)
        positions.append(q / SCALE + origin)
        if frame == end or frame % 25 == 0:
            print("CLOTH", label, int(frame), flush=True)
    bpy.context.window.scene = scene
    bpy.data.scenes.remove(sim)
    result = np.array(positions)
    if not np.isfinite(result).all():
        raise RuntimeError("Cloth solver returned non-finite positions")
    print("CLOTH_DISPLACEMENT_BU", label, float(np.max(np.linalg.norm(result - reference, axis=2))), flush=True)
    return result, matrices


def local(world, matrices):
    inverse = np.linalg.inv(matrices)
    return np.einsum("fij,fvj->fvi", inverse[:, :3, :3], world) + inverse[:, None, :3, 3]


def handoff(scene, output):
    authored_frame(scene, 370)
    sim = scene.objects["模拟"]
    matrix = np.array(sim.matrix_world)
    q = read_mdd(output / "wp1_sim_final.mdd")[370]
    last = q @ matrix[:3, :3].T + matrix[:3, 3]
    target = scene.objects["形态.001"]
    mod = target.modifiers["WP1 371 handoff"]
    visible = mod.show_viewport
    mod.show_viewport = False
    poses = []
    for frame in range(371, 386):
        authored_frame(scene, frame)
        q, _, _, matrix = world_sample(target)
        alpha = smooth((frame - 370) / 15)
        inv = np.linalg.inv(matrix)
        poses.append(((1 - alpha) * last + alpha * q) @ inv[:3, :3].T + inv[:3, 3])
    mod.show_viewport = visible
    write_mdd(output / "wp1_handoff_final.mdd", poses)
    return 385


def run(scene, stage, output, limit):
    if stage == "handoff":
        return handoff(scene, output)
    if stage == "pickup":
        start = 184
        end = min(370, start + limit - 1) if limit else 370
        world, matrices = solve(scene, scene.objects["模拟"], start, end, output, "pickup", pinned=True)
        path = output / "wp1_sim_final.mdd"
        coordinates = read_mdd(path)
        coordinates[start:end + 1] = local(world, matrices)
        write_mdd(path, coordinates)
        return end
    start, stop = (480, 669) if stage == "pot" else (750, 870)
    end = min(stop, start + limit - 1) if limit else stop
    target = scene.objects["WPC_cloth"]
    # Keep the other intervals when executing a single stage.
    path = output / "cloth.mdd"
    coordinates = read_mdd(path)
    world, matrices = solve(scene, target, start, end, output, stage, press=stage == "press")
    coordinates[start - 480:end - 480 + 1] = local(world, matrices)
    if stage == "pot" and not limit:
        authored_frame(scene, 750)
        wet, _, _, wet_matrix = world_sample(target)
        for frame in range(670, 750):
            alpha = smooth((frame - 670) / 70)
            q = (1 - alpha) * world[-1] + alpha * wet
            inv = np.linalg.inv(wet_matrix)
            coordinates[frame - 480] = q @ inv[:3, :3].T + inv[:3, 3]
    write_mdd(path, coordinates)
    return end
