"""Blender-side rig resolution; all asset-specific choices come from bindings."""
from __future__ import annotations

from dataclasses import asdict
import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

from .binding import DofBinding, PoseBinding, SceneBinding
from .motion import MotionData, ResolvedMotion


def owner(ref):
    obj = bpy.context.scene.objects.get(ref.object)
    if obj is None:
        raise ValueError(f"bound object not found: {ref.object!r}")
    if ref.bone is None:
        return obj
    if obj.type != "ARMATURE" or ref.bone not in obj.pose.bones:
        raise ValueError(f"bound bone not found: {ref.object}/{ref.bone}")
    return obj.pose.bones[ref.bone]


def _evaluated(ref):
    obj = bpy.context.scene.objects[ref.object].evaluated_get(bpy.context.evaluated_depsgraph_get())
    return obj, obj.pose.bones[ref.bone] if ref.bone else obj


def _local(ref):
    obj, value = _evaluated(ref)
    if ref.bone:
        args = {}
        if value.parent:
            args = dict(parent_matrix=value.parent.matrix,
                        parent_matrix_local=value.parent.bone.matrix_local)
        return value.bone.convert_local_to_pose(value.matrix, value.bone.matrix_local,
                                                invert=True, **args)
    # Use Blender's own parent/bone-parent inverse conversion, including
    # matrix_parent_inverse, then restore the live owner without reevaluation.
    original = owner(ref)
    previous = original.matrix_basis.copy()
    original.matrix_world = obj.matrix_world.copy()
    result = original.matrix_basis.copy()
    original.matrix_basis = previous
    return result


def _world(ref):
    obj, value = _evaluated(ref)
    if ref.bone:
        matrix = obj.matrix_world @ value.matrix
        if ref.tail:
            matrix.translation = obj.matrix_world @ value.tail
        return matrix
    return obj.matrix_world.copy()


def _pose(ref, scale):
    matrix = _world(ref)
    position, quaternion, _ = matrix.decompose()
    return [*(np.asarray(position) * scale), quaternion.x, quaternion.y, quaternion.z, quaternion.w]


def _set_world(ref, matrix):
    value = owner(ref)
    matrix = matrix.copy()
    if ref.bone:
        obj = bpy.context.scene.objects[ref.object]
        if ref.tail:
            matrix.translation -= matrix.to_3x3() @ Vector((0, value.length, 0))
        value.matrix = obj.matrix_world.inverted() @ matrix
    else:
        value.matrix_world = matrix


def _set_pose(ref, position, quaternion, scale):
    matrix = _world(ref)
    _, old_rotation, old_scale = matrix.decompose()
    rotation = old_rotation if quaternion is None else Quaternion(
        (quaternion[3], quaternion[0], quaternion[1], quaternion[2]))
    matrix = Matrix.LocRotScale(Vector(np.asarray(position) / scale), rotation, old_scale)
    _set_world(ref, matrix)


def _scalar_owner(spec):
    value = owner(spec)
    if spec.channel == "shape_key":
        keys = getattr(value.data, "shape_keys", None)
        if keys is None or spec.key not in keys.key_blocks:
            raise ValueError(f"{spec.object}: shape key not found: {spec.key}")
        return keys.key_blocks[spec.key]
    return value


def _read_dof(spec, scale):
    if spec.channel in {"rotation_euler", "location"}:
        matrix = _local(spec)
        value = (matrix.to_euler("XYZ")[spec.axis] if spec.channel == "rotation_euler"
                 else matrix.translation[spec.axis] * scale)
    else:
        value = _scalar_owner(spec)
        value = value.value if spec.channel == "shape_key" else value[spec.key]
    return (float(value) - spec.offset) / spec.factor


def _paths(spec):
    value = _scalar_owner(spec)
    if spec.channel == "shape_key":
        paths = [value.path_from_id("value")]
    elif spec.channel == "property":
        key = bpy.utils.escape_identifier(spec.key)
        paths = [value.path_from_id() + f'["{key}"]']
    else:
        if spec.channel == "location" or value.rotation_mode == "XYZ":
            paths = [(value.path_from_id(spec.channel), spec.axis)]
        else:
            paths = [value.path_from_id(name) for name in
                     ("rotation_euler", "rotation_quaternion", "rotation_axis_angle")]
    return value.id_data, paths


def _matches(curve, paths):
    return curve.data_path in paths or (curve.data_path, curve.array_index) in paths


def _drivers(spec):
    block, paths = _paths(spec)
    animation = block.animation_data
    return [] if animation is None else [curve for curve in animation.drivers
                                         if _matches(curve, paths) and not curve.mute]


def _ik_constraint(binding, group):
    spec = binding.ik[group]
    value = owner(spec.effector)
    constraint = value.constraints.get(spec.constraint)
    if constraint is None or constraint.type != "IK":
        raise ValueError(f"{group}: bound IK constraint not found")
    if constraint.target != bpy.context.scene.objects.get(spec.target.object) or (
        constraint.subtarget != (spec.target.bone or "")):
        raise ValueError(f"{group}: IK target does not match binding")
    chain, bone = [], value
    while bone is not None and (constraint.chain_count == 0 or len(chain) < constraint.chain_count):
        chain.append(bone.name)
        bone = bone.parent
    bound = {d.bone for d in binding.dofs[group].values()
             if d.object == spec.effector.object and d.channel in {"rotation_euler", "location"}}
    if not set(chain) <= bound:
        raise ValueError(f"{group}: bind the complete IK chain, including {sorted(set(chain) - bound)}")
    return constraint


def validate_timing(motion):
    scene = bpy.context.scene
    if (motion.scene_frame_start != scene.get("litchisim_time_origin", scene.frame_start)
            or not np.isclose(motion.fps, scene.render.fps / scene.render.fps_base, rtol=1e-9, atol=1e-9)):
        raise ValueError("motion timing (fps/origin) does not match the source scene")


def validate_binding(binding):
    binding.validate()
    blocked = {}
    for group, entries in binding.dofs.items():
        for name, spec in entries.items():
            value = owner(spec)
            _scalar_owner(spec)
            if spec.channel == "property" and (spec.key not in value
                    or not isinstance(value[spec.key], (int, float))):
                raise ValueError(f"{group}/{name}: numeric custom property not found")
            missing = set(spec.mute_constraints) - {c.name for c in value.constraints}
            if missing:
                raise ValueError(f"{group}/{name}: constraints not found: {sorted(missing)}")
            constraints = [c for c in value.constraints if not c.mute and c.influence > 0
                           and c.type not in {"IK", "LIMIT_ROTATION", "LIMIT_LOCATION", "LIMIT_SCALE"}
                           and c.name not in spec.mute_constraints]
            if constraints:
                blocked[f"{group}/{name}"] = "constraint takeover required: " + ", ".join(c.name for c in constraints)
            if _drivers(spec) and not spec.mute_drivers:
                blocked[f"{group}/{name}"] = "driver takeover required (including invalid driver targets)"
    for pose in binding.poses.values():
        owner(pose)
    for group, ik in binding.ik.items():
        owner(ik.target)
        for ref in ik.followers:
            owner(ref)
        if ik.base:
            owner(ik.base)
        _ik_constraint(binding, group)
    for spec in (*binding.meshes.values(), *binding.colliders.values()):
        if spec.rigid_frame:
            owner(spec.rigid_frame)
        obj = owner(PoseBinding(spec.object))
        if obj.type != "MESH":
            raise ValueError(f"{spec.object}: bound geometry is not a mesh")
        if set(spec.keep_modifiers) - {m.name for m in obj.modifiers}:
            raise ValueError(f"{spec.object}: retained modifier not found")
        if set(spec.vertex_groups) - {g.name for g in obj.vertex_groups}:
            raise ValueError(f"{spec.object}: vertex group not found")
        for indices in spec.vertex_sets.values():
            if max(indices) >= len(obj.data.vertices):
                raise ValueError(f"{spec.object}: vertex selection out of range")
        for name in spec.hide_objects:
            owner(PoseBinding(name))
    return blocked


def read_motion(binding: SceneBinding, digest: str, frames) -> MotionData:
    blocked = validate_binding(binding)
    scene = bpy.context.scene
    scale = binding.meters_per_unit or 1.
    dofs = {group: {name: [] for name in values} for group, values in binding.dofs.items()}
    references = {**binding.poses, **{group: ik.effector for group, ik in binding.ik.items()}}
    poses = {name: [] for name in references}
    for frame in frames:
        scene.frame_set(frame)
        for group, values in binding.dofs.items():
            for name, spec in values.items():
                dofs[group][name].append(_read_dof(spec, scale))
        for name, ref in references.items():
            poses[name].append(_pose(ref, scale))
    return MotionData(binding, digest, int(scene.get("litchisim_time_origin", scene.frame_start)), tuple(frames),
                      scene.render.fps / scene.render.fps_base,
                      {g: {n: np.asarray(v) for n, v in values.items()} for g, values in dofs.items()},
                      {n: np.asarray(v) for n, v in poses.items()}, blocked)


def _set_dof(spec, value, scale):
    target = owner(spec)
    for name in spec.mute_constraints:
        target.constraints[name].mute = True
    if spec.mute_drivers:
        for curve in _drivers(spec):
            curve.mute = True
    value = spec.offset + spec.factor * value
    if spec.channel == "rotation_euler":
        matrix = target.matrix_basis.copy()
        rotation = matrix.to_euler("XYZ")
        target.rotation_mode = "XYZ"
        rotation[spec.axis] = value
        location, _, stretch = matrix.decompose()
        # Blender's basis setter removes the object's delta rotation itself.
        target.matrix_basis = Matrix.LocRotScale(location, rotation, stretch)
    elif spec.channel == "location":
        delta = getattr(target, "delta_location", (0., 0., 0.))
        target.location[spec.axis] = value / scale - delta[spec.axis]
    elif spec.channel == "shape_key":
        _scalar_owner(spec).value = value
    else:
        target[spec.key] = value


def _rotation_needs_bake(value):
    if value.rotation_mode != "XYZ":
        return True
    if not hasattr(value, "delta_rotation_euler"):
        return False
    if any(value.delta_rotation_euler) or tuple(value.delta_rotation_quaternion) != (1., 0., 0., 0.):
        return True
    paths = {"delta_rotation_euler", "delta_rotation_quaternion"}
    animation = value.animation_data
    curves = [] if animation is None else list(animation.drivers)
    curves.extend(curve for holder in _action_holders(value) if holder.action
                  for group in _curves(holder.action) for curve in group)
    return any(curve.data_path in paths for curve in curves)


def resolve_motion(motion: MotionData) -> ResolvedMotion:
    motion.validate()
    validate_timing(motion)
    binding, scene = motion.binding, bpy.context.scene
    blocked = validate_binding(binding)
    scale = binding.meters_per_unit or 1.
    refs, channels, scalar_specs = {}, {}, {}
    def add_ref(ref, scope=("location", "rotation", "scale")):
        key = (ref.object, ref.bone)
        refs[key] = ref
        channels.setdefault(key, set()).update(scope)
    for edit in motion.edits:
        if edit["kind"] in {"fk", "ik"}:
            for name, spec in binding.dofs[edit["entity"]].items():
                if edit["entity"] in binding.ik and spec.channel in {"location", "rotation_euler"}:
                    add_ref(PoseBinding(spec.object, spec.bone))
                elif edit["kind"] == "fk" and name in edit["values"]:
                    if spec.channel in {"rotation_euler", "location"} and spec.mute_constraints:
                        types = {owner(spec).constraints[n].type for n in spec.mute_constraints}
                        scope = (("rotation",) if spec.channel == "rotation_euler" and
                                 types <= {"COPY_ROTATION", "LIMIT_ROTATION"}
                                 else ("location", "rotation", "scale"))
                        # Coupled constraints own a whole transform, not one axis.
                        add_ref(PoseBinding(spec.object, spec.bone), scope)
                        continue
                    if spec.channel == "rotation_euler" and _rotation_needs_bake(owner(spec)):
                        add_ref(PoseBinding(spec.object, spec.bone), ("rotation",))
                        continue
                    scalar_specs[(edit["entity"], name)] = spec
            if edit["entity"] in binding.ik:
                ik = binding.ik[edit["entity"]]
                for ref in (ik.target, ik.base, *ik.followers):
                    if ref:
                        add_ref(ref)
        else:
            ref = binding.poses[edit["entity"]]
            add_ref(ref)
    # Restore static channels as well as animated channels before each sample.
    # Without this, an edit on frame N leaks into an unkeyed frame N+1.
    owners = {owner(ref) for ref in refs.values()} | {owner(spec) for spec in scalar_specs.values()}
    initial = [(value, {name: tuple(getattr(value, name)) for name in
        ("location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale")},
        value.rotation_mode) for value in owners]
    constraints = [(c, c.mute, c.influence, getattr(c, "use_rotation", None))
                   for value in owners for c in value.constraints]
    scalars_initial = [(spec, _read_dof(spec, scale)) for spec in scalar_specs.values()
                       if spec.channel not in {"location", "rotation_euler"}]
    blocks = {owner(ref).id_data for ref in refs.values()}
    blocks.update(_paths(spec)[0] for spec in scalar_specs.values())
    drivers = [(curve, curve.mute) for block in blocks
               if block.animation_data for curve in block.animation_data.drivers]
    for block in blocks:
        _copy_actions(block)
    animated = [(block, curve, curve.mute) for block in blocks for holder in _action_holders(block)
                if holder.action for curves in _curves(holder.action) for curve in curves]
    transforms = [dict(owner=asdict(ref), channels=sorted(channels[key]), matrices=[]) for key, ref in refs.items()]
    scalars = [dict(spec=asdict(spec), values=[]) for spec in scalar_specs.values()]
    achieved_dofs = {g: {n: [] for n in values} for g, values in binding.dofs.items()}
    references = {**binding.poses, **{g: ik.effector for g, ik in binding.ik.items()}}
    achieved_poses = {name: [] for name in references}
    report = []
    for frame in motion.frames:
        for value, state, mode in initial:
            value.rotation_mode = mode
            for name, raw in state.items():
                setattr(value, name, raw)
        for spec, value in scalars_initial:
            _set_dof(spec, value, scale)
        for curve, mute in drivers:
            curve.mute = mute
        for _, curve, mute in animated:
            curve.mute = mute
        for constraint, mute, influence, rotation in constraints:
            constraint.mute, constraint.influence = mute, influence
            if rotation is not None:
                constraint.use_rotation = rotation
        scene.frame_set(frame)
        active = [(e, e["frames"].index(frame)) for e in motion.edits if frame in e["frames"]]
        muted = {}
        for edit, _ in active:
            if edit["kind"] == "fk":
                for name in edit["values"]:
                    block, paths = _paths(binding.dofs[edit["entity"]][name])
                    muted.setdefault(block, set()).update(paths)
            else:
                ref = binding.ik[edit["entity"]].target if edit["kind"] == "ik" else binding.poses[edit["entity"]]
                value = owner(ref)
                muted.setdefault(value.id_data, set()).update(value.path_from_id(p) for p in
                    ("location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale"))
            if edit["kind"] in {"fk", "ik"} and edit["entity"] in binding.ik:
                ik = binding.ik[edit["entity"]]
                chain = [PoseBinding(d.object, d.bone) for d in binding.dofs[edit["entity"]].values()
                         if edit["kind"] == "ik" and d.channel in {"rotation_euler", "location"}]
                for ref in (ik.base, *ik.followers, *chain):
                    if ref:
                        value = owner(ref)
                        muted.setdefault(value.id_data, set()).update(value.path_from_id(p) for p in
                            ("location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale"))
        for block, curve, _ in animated:
            if _matches(curve, muted.get(block, ())):
                curve.mute = True
        bpy.context.view_layer.update()
        # Explicit base/object poses define the frame in which FK/IK operates.
        for edit, index in active:
            if edit["kind"] == "pose":
                _set_pose(binding.poses[edit["entity"]], edit["positions"][index],
                          None if edit["quaternions"] is None else edit["quaternions"][index], scale)
                bpy.context.view_layer.update()
        mounts = {}
        for edit, _ in active:
            if edit["kind"] in {"fk", "ik"} and edit["entity"] in binding.ik:
                ik = binding.ik[edit["entity"]]
                mounts[edit["entity"]] = (_world(ik.effector), _world(ik.base) if ik.base else None,
                    [(ref, _world(ref)) for ref in ik.followers])
        for edit, index in active:
            if edit["kind"] == "fk":
                if edit["entity"] in binding.ik:
                    _ik_constraint(binding, edit["entity"]).mute = True
                for name, values in edit["values"].items():
                    if reason := blocked.get(f"{edit['entity']}/{name}"):
                        raise ValueError(reason)
                    _set_dof(binding.dofs[edit["entity"]][name], values[index], scale)
        bpy.context.view_layer.update()
        # Some authored scenes parent an arm base under a movable hand mount.
        # Move the declared mount with the wrist while retaining the arm base.
        for group, (old_ee, base, followers) in mounts.items():
            if any(e["kind"] == "ik" and e["entity"] == group for e, _ in active):
                continue
            ik = binding.ik[group]
            delta = _world(ik.effector) @ old_ee.inverted()
            for ref, matrix in followers:
                _set_world(ref, delta @ matrix)
            bpy.context.view_layer.update()
            if base is not None:
                _set_world(ik.base, base)
            bpy.context.view_layer.update()
        for edit, index in active:
            if edit["kind"] != "ik":
                continue
            spec = binding.ik[edit["entity"]]
            old_ee, base, followers = mounts[edit["entity"]]
            quaternion = None if edit["quaternions"] is None else edit["quaternions"][index]
            _set_pose(spec.target, edit["positions"][index], quaternion, scale)
            constraint = _ik_constraint(binding, edit["entity"])
            constraint.mute, constraint.influence = False, 1.
            constraint.use_rotation = quaternion is not None
            if base is not None:
                _set_world(spec.base, base)
            bpy.context.view_layer.update()
            actual = _pose(spec.effector, scale)
            position_error = float(np.linalg.norm(np.asarray(actual[:3]) - edit["positions"][index]))
            rotation_error = (0. if quaternion is None else float(2 * np.arccos(
                np.clip(abs(np.dot(actual[3:], quaternion)), 0, 1))))
            limits_ok = all(d.limits is None or d.limits[0] - 1e-5 <= _read_dof(d, scale) <= d.limits[1] + 1e-5
                            for d in binding.dofs[edit["entity"]].values())
            converged = position_error <= spec.position_tolerance and rotation_error <= spec.rotation_tolerance and limits_ok
            report.append(dict(group=edit["entity"], frame=frame, position_error=position_error,
                               rotation_error=rotation_error, limits_ok=limits_ok, converged=converged, unit=motion.length_unit))
            if not converged:
                raise ValueError(f"IK target unreachable or unresolved at frame {frame}: "
                                 f"position residual={position_error:g}, rotation residual={rotation_error:g}, limits_ok={limits_ok}")
            if followers:
                delta = _world(spec.effector) @ old_ee.inverted()
                chain = {(d.object, d.bone): PoseBinding(d.object, d.bone)
                         for d in binding.dofs[edit["entity"]].values()
                         if d.channel in {"rotation_euler", "location"}}
                solved = [(ref, _local(ref)) for ref in chain.values()]
                target_world = _world(spec.target)
                constraint.mute = True
                for ref, matrix in followers:
                    _set_world(ref, delta @ matrix)
                bpy.context.view_layer.update()
                if base is not None:
                    _set_world(spec.base, base)
                bpy.context.view_layer.update()
                _set_world(spec.target, target_world)
                for ref, matrix in solved:
                    owner(ref).matrix_basis = matrix
                bpy.context.view_layer.update()
        bpy.context.view_layer.update()
        for edit, index in active:
            if edit["kind"] == "fk":
                for name, values in edit["values"].items():
                    error = abs(_read_dof(binding.dofs[edit["entity"]][name], scale) - values[index])
                    if error > 1e-5:
                        raise ValueError(f"FK command not achieved: {edit['entity']}/{name}, frame={frame}, residual={error:g}")
            elif edit["kind"] == "pose":
                actual = _pose(binding.poses[edit["entity"]], scale)
                error = float(np.linalg.norm(np.asarray(actual[:3]) - edit["positions"][index]))
                rotation_error = 0. if edit["quaternions"] is None else float(2 * np.arccos(
                    np.clip(abs(np.dot(actual[3:], edit["quaternions"][index])), 0, 1)))
                if error > 1e-5 * scale or rotation_error > 1e-3:
                    raise ValueError(f"pose command not achieved: {edit['entity']}, frame={frame}, residual={error:g}/{rotation_error:g}")
        for track, ref in zip(transforms, refs.values()):
            track["matrices"].append(np.asarray(_local(ref)))
        for track, spec in zip(scalars, scalar_specs.values()):
            track["values"].append(_read_dof(spec, scale))
        for group, values in binding.dofs.items():
            for name, spec in values.items():
                achieved_dofs[group][name].append(_read_dof(spec, scale))
        for name, ref in references.items():
            achieved_poses[name].append(_pose(ref, scale))
    for track in transforms:
        track["matrices"] = np.asarray(track["matrices"])
    for track in scalars:
        track["values"] = np.asarray(track["values"])
    sampled = MotionData(binding, motion.source_sha256, motion.scene_frame_start, motion.frames, motion.fps,
        {g: {n: np.asarray(v) for n, v in values.items()} for g, values in achieved_dofs.items()},
        {n: np.asarray(v) for n, v in achieved_poses.items()}, blocked)
    return ResolvedMotion(sampled, transforms, scalars, report)


def _curves(action):
    if hasattr(action, "fcurves"):
        yield action.fcurves
    for layer in action.layers:
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", ()):
                yield bag.fcurves


def _action_holders(block):
    animation = block.animation_data
    return [] if animation is None else [animation,
        *(strip for track in animation.nla_tracks for strip in track.strips if strip.type == "CLIP")]


def _copy_actions(block):
    for holder in _action_holders(block):
        if holder.action is not None:
            slot = holder.action_slot.identifier if holder.action_slot else None
            holder.action = holder.action.copy()
            if slot:
                holder.action_slot = next(s for s in holder.action.slots if s.identifier == slot)


def _detach_channels(block, paths, prefixes):
    animation = block.animation_data
    if animation is None:
        return
    if animation.action and (animation.action_blend_type != "REPLACE"
                             or animation.action_influence != 1.):
        raise ValueError(f"{block.name}: bake weighted/additive active actions before overriding channels")
    _copy_actions(block)
    for holder in _action_holders(block):
        if holder.action is None:
            continue
        for curves in _curves(holder.action):
            for curve in list(curves):
                if _matches(curve, paths) or any(curve.data_path.startswith(p) for p in prefixes):
                    curves.remove(curve)
    for curve in list(animation.drivers):
        if _matches(curve, paths) or any(curve.data_path.startswith(p) for p in prefixes):
            animation.drivers.remove(curve)


def apply_resolved(resolved: ResolvedMotion) -> None:
    """Bake achieved local transforms only; no solver or IK runs during replay."""
    resolved.validate()
    blocks = {}
    transform_paths = {"location": ("location",), "rotation":
        ("rotation_euler", "rotation_quaternion", "rotation_axis_angle"), "scale": ("scale",)}
    def scope(track):
        return track.get("channels", ("location", "rotation", "scale"))
    def constraints_for(value, track):
        if set(scope(track)) == {"rotation"}:
            return [c for c in value.constraints if c.type in {"COPY_ROTATION", "LIMIT_ROTATION"}]
        return list(value.constraints)
    for track in resolved.transforms:
        value = owner(PoseBinding(**track["owner"]))
        paths, prefixes = blocks.setdefault(value.id_data, (set(), set()))
        paths.update(value.path_from_id(p) for channel in scope(track) for p in transform_paths[channel])
        if hasattr(value, "delta_location"):
            paths.update(value.path_from_id("delta_" + p) for channel in scope(track)
                         for p in transform_paths[channel] if p != "rotation_axis_angle")
        prefixes.update(c.path_from_id() + "." for c in constraints_for(value, track))
    for track in resolved.scalars:
        spec = DofBinding(**track["spec"])
        block, paths = _paths(spec)
        blocks.setdefault(block, (set(), set()))[0].update(paths)
        value = owner(spec)
        blocks.setdefault(value.id_data, (set(), set()))[1].update(
            value.constraints[name].path_from_id() + "." for name in spec.mute_constraints)
    for block, (paths, prefixes) in blocks.items():
        _detach_channels(block, paths, prefixes)
    for track in resolved.transforms:
        value = owner(PoseBinding(**track["owner"]))
        for constraint in constraints_for(value, track):
            constraint.mute = True
        if hasattr(value, "delta_location"):
            if "location" in scope(track):
                value.delta_location = (0, 0, 0)
            if "rotation" in scope(track):
                value.delta_rotation_euler = (0, 0, 0)
                value.delta_rotation_quaternion = (1, 0, 0, 0)
            if "scale" in scope(track):
                value.delta_scale = (1, 1, 1)
    previous = {}
    for index, frame in enumerate(resolved.motion.frames):
        bpy.context.scene.frame_set(frame)
        for track in resolved.transforms:
            ref = PoseBinding(**track["owner"])
            value = owner(ref)
            matrix = Matrix(track["matrices"][index].tolist())
            location, rotation, scale = matrix.decompose()
            if not np.allclose(Matrix.LocRotScale(location, rotation, scale), matrix, atol=1e-5):
                raise ValueError(f"{ref.object}/{ref.bone}: cannot bake a sheared local transform")
            key = (ref.object, ref.bone)
            if key in previous and rotation.dot(previous[key]) < 0:
                rotation.negate()
            previous[key] = rotation.copy()
            paths = []
            if "location" in scope(track):
                value.location = location
                paths.append("location")
            if "rotation" in scope(track):
                value.rotation_mode = "QUATERNION"
                value.rotation_quaternion = rotation
                paths.append("rotation_quaternion")
            if "scale" in scope(track):
                value.scale = scale
                paths.append("scale")
            for path in paths:
                value.keyframe_insert(data_path=path, frame=frame)
        for track in resolved.scalars:
            spec = DofBinding(**track["spec"])
            _set_dof(spec, track["values"][index], resolved.motion.binding.meters_per_unit or 1.)
            value = _scalar_owner(spec)
            if spec.channel in {"rotation_euler", "location"}:
                value.keyframe_insert(data_path=spec.channel, index=spec.axis, frame=frame)
            else:
                path = "value" if spec.channel == "shape_key" else f'["{bpy.utils.escape_identifier(spec.key)}"]'
                value.keyframe_insert(data_path=path, frame=frame)
    for block, (paths, _) in blocks.items():
        if block.animation_data and block.animation_data.action:
            for curves in _curves(block.animation_data.action):
                for curve in curves:
                    if _matches(curve, paths):
                        for key in curve.keyframe_points:
                            key.interpolation = "LINEAR"
    bpy.context.scene.frame_set(resolved.motion.frames[0])


def override_visibility(names, *, hidden):
    for name in names:
        obj = owner(PoseBinding(name))
        _detach_channels(obj, {"hide_render", "hide_viewport"}, set())
        obj.hide_render = obj.hide_viewport = hidden
        obj.hide_set(hidden)
        if not hidden:
            # A source phase may hide an entire collection. Link only the
            # simulated object through a visible derived-scene collection;
            # revealing the original collection could expose old stand-ins.
            scene = bpy.context.scene
            replay = scene.collection.children.get("LitchiSim simulation replay")
            if replay is None:
                replay = bpy.data.collections.new("LitchiSim simulation replay")
                scene.collection.children.link(replay)
            replay.hide_render = replay.hide_viewport = False
            if obj.name not in replay.objects:
                replay.objects.link(obj)
