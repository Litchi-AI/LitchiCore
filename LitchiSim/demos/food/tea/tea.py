"""Bullet tea pour, cloth attachment, and embedded Blender particle playback.

Adapted from tea_continuous_sim's solve_tea_rigidbody.py, solve_trial_seed.py,
bake_cloth_attachment.py and apply_wp_tea.py (LitchiSim, 2026-10-10).
"""
import math
import struct

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from common import authored_frame, mesh_cache, mesh_sample, new_mesh, world_sample, write_mdd
from config import (FPS, MOUTH_LOCAL, POT, LID, TEA_COUNT, TEA_GRAVITY,
                    TEA_GROUPS, TEA_SEED, TEA_SIZE, TEA_SUBSTEPS, TEA_UPDATE_RATE)


def emissions(scene):
    rng = np.random.default_rng(TEA_SEED)
    frames = np.arange(552, 608.01, 0.25)
    matrices = []
    for frame in frames:
        authored_frame(scene, frame, subframe=float(frame % 1))
        matrices.append(np.array(scene.objects["Bag"].matrix_world))
    matrices = np.array(matrices)
    axes = matrices[:, :3, 2].copy()
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    rate = np.maximum(-axes[:, 2], 0) * np.sin(np.clip((frames - 553) / 42, 0, 1) * np.pi)**1.2
    cdf = np.cumsum(rate)
    if cdf[-1] <= 0:
        raise ValueError("The packet never tilts far enough to emit tea")
    cdf /= cdf[-1]
    birth = np.ceil(np.interp((np.arange(TEA_COUNT) + rng.uniform(.08, .92, TEA_COUNT)) / TEA_COUNT,
                             cdf, frames) * TEA_UPDATE_RATE) / TEA_UPDATE_RATE
    positions, velocities = [], []
    for b in birth:
        k = int(np.argmin(np.abs(frames - b)))
        m, axis = matrices[k], axes[k]
        u = m[:3, 0] / np.linalg.norm(m[:3, 0])
        v = np.cross(axis, u)
        v /= np.linalg.norm(v)
        angle, radius = rng.uniform(0, 2 * np.pi), .45 * math.sqrt(rng.random())
        p = m[:3, :3] @ np.array(MOUTH_LOCAL) + m[:3, 3]
        positions.append(p + radius * (math.cos(angle) * u + math.sin(angle) * v) + axis * .12)
        velocity = np.r_[rng.normal(0, .55, 2), -rng.uniform(.7, 1.8)] + axis * 2.5
        velocity[2] -= 3
        velocities.append(velocity)
    rotations = rng.normal(size=(TEA_COUNT, 4))
    rotations /= np.linalg.norm(rotations, axis=1)[:, None]
    return birth, np.array(positions), np.array(velocities), rotations


def rigid_body(obj, active):
    bpy.context.view_layer.objects.active = obj
    for selected in bpy.context.selected_objects:
        selected.select_set(False)
    obj.select_set(True)
    bpy.ops.rigidbody.object_add(type="ACTIVE" if active else "PASSIVE")
    rb = obj.rigid_body
    rb.collision_shape = "CONVEX_HULL" if active else "MESH"
    rb.mesh_source = "FINAL"
    rb.use_margin = True
    rb.collision_margin = .005
    rb.friction, rb.restitution = .85, .06
    if active:
        rb.mass, rb.linear_damping, rb.angular_damping = .001, 0, .35
    else:
        rb.kinematic = True
        rb.use_deform = True
        rb.collision_collections = (True,) * 20
    return rb


def run(scene, output, limit):
    end = min(870, 550 + limit - 1) if limit else 870
    native_end = min(645, end)
    birth, initial, velocity, rotation = emissions(scene)
    frames = np.arange(550, end + 1)
    cloth, lid = [], []
    for frame in frames:
        authored_frame(scene, frame)
        q, _, triangles, _ = world_sample(scene.objects["WPC_cloth"])
        cloth.append(q)
        lq, lf, _, _ = world_sample(scene.objects[LID])
        lid.append(lq)
    cloth = np.array(cloth)
    authored_frame(scene, 550)
    pot, pf, _, _ = world_sample(scene.objects[POT])
    templates = []
    basis = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    emitter = scene.objects["茶叶发射"]
    for source in emitter.particle_systems[0].settings.instance_collection.objects:
        q, faces, _, _ = mesh_sample(source)
        templates.append((q @ basis.T * TEA_SIZE, faces))
    sim = bpy.data.scenes.new("Tea isolated rigid bodies")
    bpy.context.window.scene = sim
    rate = TEA_UPDATE_RATE
    sim.render.fps = FPS * rate
    sim.frame_start, sim.frame_end = 550 * rate, native_end * rate
    sim.use_gravity, sim.gravity = True, (0, 0, -TEA_GRAVITY)
    for name, q, faces, motion in [("Cloth", cloth[0], triangles.tolist(), cloth),
                                    ("Pot", pot, pf, None), ("Lid", lid[0], lf, lid)]:
        obj = new_mesh(sim, name, q, faces)
        if motion is not None:
            path = output / ("tea_" + name.lower() + ".mdd")
            write_mdd(path, motion)
            mod = mesh_cache(obj, path, 550)
            mod.frame_scale = 1 / rate
        rigid_body(obj, False)
    actors = []
    for i in range(TEA_COUNT):
        q, faces = templates[i % len(templates)]
        obj = new_mesh(sim, "Tea %03d" % i, q, faces)
        rb = rigid_body(obj, True)
        rb.collision_collections = (False,) * 20
        rb.use_deactivation = True
        rb.deactivate_linear_velocity = .02
        rb.deactivate_angular_velocity = .02
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = rotation[i]
        obj.keyframe_insert("rotation_quaternion", frame=550 * rate)
        b = birth[i]
        for frame in sorted(set([550., b - 2, b - 1, b])):
            obj.location = (initial[i] + velocity[i] * (frame - b) / FPS
                            if frame >= b - 1 else np.array([100 + i, 100, -100]))
            obj.keyframe_insert("location", frame=frame * rate)
        rb.kinematic = True
        obj.keyframe_insert("rigid_body.kinematic", frame=550 * rate)
        obj.keyframe_insert("rigid_body.kinematic", frame=b * rate)
        rb.kinematic = False
        obj.keyframe_insert("rigid_body.kinematic", frame=b * rate + 1)
        for layer in obj.animation_data.action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        for key in curve.keyframe_points:
                            key.interpolation = "CONSTANT" if "kinematic" in curve.data_path else "LINEAR"
        actors.append(obj)
    world = sim.rigidbody_world
    world.substeps_per_frame = TEA_SUBSTEPS // rate
    world.solver_iterations = 60
    world.use_split_impulse = True
    cache = world.point_cache
    cache.frame_start, cache.frame_end = sim.frame_start, sim.frame_end
    positions, rotations = [], []
    for frame in range(sim.frame_start, sim.frame_end + 1):
        for i, obj in enumerate(actors):
            flags = tuple(bool(g == i % TEA_GROUPS and frame > birth[i] * rate) for g in range(20))
            if tuple(obj.rigid_body.collision_collections) != flags:
                obj.rigid_body.collision_collections = flags
        sim.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        if frame % rate == 0:
            poses = [o.evaluated_get(graph).matrix_world.copy() for o in actors]
            positions.append([p.translation[:] for p in poses])
            rotations.append([p.to_quaternion()[:] for p in poses])
        if frame % (25 * rate) == 0:
            print("TEA_RIGID", frame / rate, flush=True)
    positions, rotations = np.array(positions), np.array(rotations)
    bpy.context.window.scene = scene
    bpy.data.scenes.remove(sim)
    # At the end of the pour, retain each leaf's nearest material triangle.
    # This is a one-way attachment approximation; the press does not solve tea.
    if end > native_end:
        index = native_end - 550
        tree = BVHTree.FromPolygons(cloth[index].tolist(), triangles.tolist(), all_triangles=True)
        bindings = []
        for p in positions[-1]:
            hit, normal, face, _ = tree.find_nearest(Vector(p))
            ids = triangles[face]
            tri = cloth[index, ids]
            weights = np.linalg.lstsq(np.vstack([tri.T, np.ones(3)]), np.r_[hit, 1], rcond=None)[0]
            weights = np.maximum(weights, 0)
            weights /= weights.sum()
            bindings.append((ids, weights, p - weights @ tri))
        tail = [np.array([w @ q[ids] + offset for ids, w, offset in bindings]) for q in cloth[index + 1:]]
        positions = np.concatenate([positions, tail])
        rotations = np.concatenate([rotations, np.repeat(rotations[-1:], len(tail), axis=0)])
    trajectory = dict(frames=frames, birth=birth, size=np.full(TEA_COUNT, TEA_SIZE),
                      location=positions, rotation=rotations,
                      velocity=np.concatenate([velocity[None], np.diff(positions, axis=0) * FPS]),
                      angular_velocity=np.zeros_like(positions))
    np.savez_compressed(output / "tea.npz", **trajectory)
    install(scene, emitter, output, trajectory)
    active = birth <= native_end
    displacement = np.linalg.norm(positions[native_end - 550, active] - initial[active], axis=1)
    print("TEA_EMITTED", int(active.sum()), "MAX_DISPLACEMENT_BU", float(displacement.max()) if len(displacement) else 0, flush=True)
    return end


def install(scene, emitter, output, trajectory):
    ps = emitter.particle_systems[0]
    cache = ps.point_cache
    bpy.context.view_layer.objects.active = emitter
    with bpy.context.temp_override(scene=scene, object=emitter, active_object=emitter, point_cache=cache):
        bpy.ops.ptcache.free_bake()
    settings = ps.settings
    settings.count = len(trajectory["birth"])
    settings.frame_start, settings.frame_end = float(trajectory["birth"].min()), float(trajectory["birth"].max())
    settings.lifetime = 1000
    settings.physics_type = "NEWTON"
    settings.effector_weights.all = 0
    settings.effector_weights.gravity = 0
    cache.name = "TeaResimulated"
    cache.frame_start, cache.frame_end = int(trajectory["frames"][0]), int(trajectory["frames"][-1])
    cache.frame_step = 1
    cache.use_disk_cache = False
    seed = output / "particle_seed.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(seed), check_existing=False, relative_remap=True)
    scene.frame_set(cache.frame_start)
    with bpy.context.temp_override(scene=scene, object=emitter, active_object=emitter, point_cache=cache):
        bpy.ops.ptcache.bake(bake=True)
    if not cache.is_baked:
        raise RuntimeError("Particle cache allocation failed")
    cache.use_disk_cache = True
    folder = output / ("blendcache_" + seed.stem)
    folder.mkdir(exist_ok=True)
    dtype = np.dtype([("index", "<u4"), ("location", "<f4", (3,)), ("velocity", "<f4", (3,)),
                      ("rotation", "<f4", (4,)), ("angular_velocity", "<f4", (3,)),
                      ("size", "<f4"), ("times", "<f4", (3,))])
    records = np.zeros(len(trajectory["birth"]), dtype=dtype)
    records["index"] = np.arange(len(records))
    records["size"] = trajectory["size"]
    records["times"][:, 0] = trajectory["birth"]
    records["times"][:, 1] = trajectory["birth"] + 1000
    records["times"][:, 2] = 1000
    for i, frame in enumerate([0, *trajectory["frames"]]):
        if i:
            for field in ("location", "velocity", "rotation", "angular_velocity"):
                records[field] = trajectory[field][i - 1]
        path = folder / f"{cache.name}_{int(frame):06d}_{cache.index:02d}.bphys"
        path.write_bytes(b"BPHYSICS" + struct.pack("<III", 1, len(records), 127) + records.tobytes())
    cache.use_disk_cache = False
    if not cache.is_baked:
        raise RuntimeError("Particle cache import failed")
