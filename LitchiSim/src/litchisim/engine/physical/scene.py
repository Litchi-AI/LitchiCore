"""Typed construction session; Newton builders never cross the public boundary."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from pathlib import PurePath

import newton
import numpy as np
import warp as wp

from . import assets
from .specs import ArticulationSpec, BackendConfig, ObjectHandle, RigidSpec, VisualSpec


@dataclass(frozen=True)
class ObjectLayout:
    handle: ObjectHandle
    body_start: int
    body_count: int
    q_start: int
    q_count: int
    qd_start: int
    qd_count: int
    root_q_count: int
    root_qd_count: int
    joint_start: int
    joint_count: int
    shape_start: int
    shape_count: int
    body_names: tuple[str, ...]
    dof_names: tuple[str, ...]
    shape_names: tuple[str, ...]
    shape_indices: tuple[int, ...]
    has_free_root: bool


@dataclass(frozen=True)
class SceneAssembly:
    model: newton.Model
    objects: tuple[ObjectLayout, ...]
    world_count: int


@dataclass
class _Object:
    spec: ArticulationSpec | RigidSpec
    template: newton.ModelBuilder
    operations: list[tuple[str, tuple]] = field(default_factory=list)


def _names(labels):
    return tuple(PurePath(label).name for label in labels)


def _matches(labels, patterns):
    if isinstance(patterns, str):
        patterns = (patterns,)
    matched = [index for index, label in enumerate(labels)
               if any(fnmatchcase(label, pattern) or fnmatchcase(PurePath(label).name, pattern)
                      for pattern in patterns)]
    if not matched:
        raise ValueError(f"No scene labels match {patterns}")
    return matched


class SceneSession:
    """Build homogeneous worlds with independent physical property values.

    Semantic handles use the same slot across worlds. Each world must add the
    same topology in source order; poses and physical values may differ.
    """

    def __init__(self, config: BackendConfig, device: str):
        self.config = config
        self.device = device
        self._worlds: list[list[_Object]] = []
        self._visuals: list[list[VisualSpec]] = []
        self._contact_pairs = []
        self._templates = {}
        self._frozen = False

    def _mutable(self):
        if self._frozen:
            raise RuntimeError("Scene topology is frozen after finalize()")

    def add_world(self) -> int:
        self._mutable()
        self._worlds.append([])
        self._visuals.append([])
        self._contact_pairs.append([])
        return len(self._worlds) - 1

    def _add(self, env_id: int, spec, make):
        self._mutable()
        world = self._worlds[env_id]
        if any(obj.spec.name == spec.name for obj in world):
            raise ValueError(f"Duplicate object name in world {env_id}: {spec.name}")
        key = replace(spec, position=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))
        if key not in self._templates:
            self._templates[key] = make(key)
        world.append(_Object(spec, self._templates[key]))
        return ObjectHandle(len(world) - 1, spec.name)

    def add_articulation(self, env_id: int, spec: ArticulationSpec) -> ObjectHandle:
        return self._add(env_id, spec, assets.articulation)

    def add_rigid(self, env_id: int, spec: RigidSpec) -> ObjectHandle:
        return self._add(env_id, spec, assets.rigid)

    def add_visual(self, env_id: int, spec: VisualSpec):
        self._mutable()
        self._visuals[env_id].append(spec)

    def _object(self, env_id, handle):
        obj = self._worlds[env_id][handle.slot]
        if obj.spec.name != handle.name:
            raise ValueError(f"Object handle does not belong to world {env_id}: {handle}")
        return obj

    def get_body_names(self, env_id: int, handle: ObjectHandle):
        return _names(self._object(env_id, handle).template.body_label)

    def get_colliding_shape_names(self, env_id, handle, patterns=("*",)):
        template = self._object(env_id, handle).template
        labels = [label for label, flags in zip(template.shape_label, template.shape_flags)
                  if flags & int(newton.ShapeFlags.COLLIDE_SHAPES)]
        return tuple(PurePath(labels[index]).name for index in _matches(labels, patterns))

    def _operation(self, env_id, handle, name, *args):
        self._mutable()
        self._object(env_id, handle).operations.append((name, args))

    def set_body_inertial_properties(self, env_id, handle, body_name, mass=None, com=None, inertia=None):
        self._operation(env_id, handle, "inertial", body_name, mass, com, inertia)

    def scale_body_masses(self, env_id, handle, patterns, scales):
        self._operation(env_id, handle, "mass_scales", patterns, tuple(float(s) for s in scales))

    def scale_shape_friction(self, env_id, handle, patterns, scale):
        self._operation(env_id, handle, "friction_scale", patterns, float(scale))

    def set_shape_frictions(self, env_id, handle, patterns, values):
        self._operation(env_id, handle, "friction_values", patterns, tuple(values))

    def set_contact_pair_friction(self, env_id, first, second, sliding_friction,
                                  contact_time_constant=0.005, contact_damping_ratio=1.0):
        """Set isotropic sliding friction for all colliders of two objects.

        Explicit MuJoCo pairs override its default coefficient combination.
        They enable contact between these colliders, so this method is intended
        for distinct objects whose collision is part of the scene contract.
        Torsional/rolling friction is inactive (contact dimension three).
        """
        self._mutable()
        self._object(env_id, first)
        self._object(env_id, second)
        values = (sliding_friction, contact_time_constant, contact_damping_ratio)
        if first == second or not np.isfinite(values).all() or sliding_friction < 0 \
                or contact_time_constant <= 0 or contact_damping_ratio <= 0:
            raise ValueError("Contact friction requires distinct objects and finite nonnegative/positive values")
        pair = tuple(sorted((first.slot, second.slot)))
        if any(existing[:2] == pair for existing in self._contact_pairs[env_id]):
            raise ValueError("A contact pair can have only one friction override")
        self._contact_pairs[env_id].append((*pair, *map(float, values)))

    def set_geometry_scale(self, env_id, handle, scale):
        self._operation(env_id, handle, "geometry_scale", tuple(scale))

    def set_pd_gains(self, env_id, handle, names, kp, kd, effort_limit=None):
        self._operation(env_id, handle, "gains", tuple(names), kp, kd, effort_limit)

    def _apply(self, builder, obj, body_start, shape_start, qd_start):
        template = obj.template
        for kind, args in obj.operations:
            if kind == "inertial":
                name, mass, com, inertia = args
                matches = _matches(template.body_label, (name,))
                if len(matches) != 1:
                    raise ValueError(f"Expected one body named {name}")
                assets.set_inertial(builder, body_start + matches[0], mass, com, inertia)
            elif kind == "mass_scales":
                patterns, scales = args
                matches = _matches(template.body_label, patterns)
                if len(matches) != len(scales) or any(not np.isfinite(s) or s <= 0 for s in scales):
                    raise ValueError("Provide one finite positive mass scale per matched body")
                for local, scale in zip(matches, scales):
                    body = body_start + local
                    builder.body_mass[body] *= scale
                    builder.body_inv_mass[body] /= scale
                    builder.body_inertia[body] = builder.body_inertia[body] * scale
                    builder.body_inv_inertia[body] = builder.body_inv_inertia[body] / scale
            elif kind in ("friction_scale", "friction_values"):
                patterns, values = args
                matches = [index for index in _matches(template.shape_label, patterns)
                           if template.shape_flags[index] & int(newton.ShapeFlags.COLLIDE_SHAPES)]
                values = (values,) * len(matches) if kind == "friction_scale" else values
                if not matches or len(matches) != len(values) or any(not np.isfinite(v) or v < 0 for v in values):
                    raise ValueError("Provide one finite nonnegative friction value per matched collider")
                for local, value in zip(matches, values):
                    index = shape_start + local
                    if kind == "friction_scale":
                        builder.shape_material_mu[index] *= value
                    else:
                        builder.shape_material_mu[index] = value
            elif kind == "geometry_scale":
                scale = np.asarray(args[0], dtype=float)
                if template.body_count != 1 or scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
                    raise ValueError("Geometry scale requires one rigid body and three finite positive values")
                inertia = np.asarray(builder.body_inertia[body_start]).reshape(3, 3)
                second_moment = 0.5 * np.trace(inertia) * np.eye(3) - inertia
                second_moment *= scale[:, None] * scale[None, :]
                inertia = np.trace(second_moment) * np.eye(3) - second_moment
                builder.body_inertia[body_start] = wp.mat33(*inertia.reshape(-1))
                builder.body_inv_inertia[body_start] = wp.inverse(builder.body_inertia[body_start])
                builder.body_com[body_start] = wp.vec3(*(np.asarray(builder.body_com[body_start]) * scale))
                for index in range(shape_start, shape_start + template.shape_count):
                    builder.shape_scale[index] = tuple(np.asarray(builder.shape_scale[index]) * scale)
                    xform = builder.shape_transform[index]
                    builder.shape_transform[index] = wp.transform(
                        wp.vec3(*(np.asarray(wp.transform_get_translation(xform)) * scale)),
                        wp.transform_get_rotation(xform))
                    builder.shape_collision_radius[index] *= float(scale.max())
            elif kind == "gains":
                names, kp, kd, effort = args
                source = getattr(template, "_mjcf_source_model", None)
                dofs = (assets.mjcf_scalar_dofs(template, source) if source is not None
                        else dict(zip(_names(template.joint_label), template.joint_qd_start)))
                indices = [qd_start + dofs[name] for name in names]
                for attribute, values in (("joint_target_ke", kp), ("joint_target_kd", kd),
                                          ("joint_effort_limit", effort)):
                    if values is not None:
                        values = np.broadcast_to(np.asarray(values), (len(indices),))
                        if not np.isfinite(values).all() or np.any(values < 0):
                            raise ValueError("Actuator gains and effort limits must be finite and nonnegative")
                        for index, value in zip(indices, values):
                            getattr(builder, attribute)[index] = float(value)

    @staticmethod
    def _layout(obj, slot, body_start, shape_start, joint_start, q_start, qd_start):
        template = obj.template
        free = template.joint_type[0] == newton.JointType.FREE
        root_q, root_qd = (7, 6) if free else (0, 0)
        if template.joint_coord_count - root_q != template.joint_dof_count - root_qd:
            raise ValueError("physical/v1 currently supports scalar joints plus an optional free root")
        source = getattr(template, "_mjcf_source_model", None)
        if source is not None:
            scalar_dofs = assets.mjcf_scalar_dofs(template, source)
            dofs = tuple(sorted(scalar_dofs, key=scalar_dofs.__getitem__))
        else:
            dofs = tuple(PurePath(label).name for index, label in enumerate(template.joint_label)
                         if sum(template.joint_dof_dim[index]) and not (index == 0 and free))
        return ObjectLayout(
            ObjectHandle(slot, obj.spec.name), body_start, template.body_count,
            q_start, template.joint_coord_count, qd_start, template.joint_dof_count,
            root_q, root_qd, joint_start, template.joint_count,
            shape_start, template.shape_count, _names(template.body_label), dofs,
            _names(template.shape_label),
            tuple(shape_start + i for i, flags in enumerate(template.shape_flags)
                  if flags & int(newton.ShapeFlags.COLLIDE_SHAPES)), free,
        )

    def _finalize(self) -> SceneAssembly:
        self._mutable()
        if not self._worlds or not self._worlds[0]:
            raise ValueError("A physical scene needs at least one world and one object")
        builder = assets.new_builder()
        builder.gravity = self.config.gravity
        layouts = []
        visual_templates = {}
        reference_topology = None
        for env_id, world in enumerate(self._worlds):
            topology = [(obj.spec.name, tuple(obj.template.body_label), tuple(obj.template.joint_label),
                         tuple(obj.template.shape_label), tuple(obj.template.joint_type),
                         tuple(obj.template.joint_parent), tuple(obj.template.joint_child),
                         tuple(obj.template.shape_type), tuple(obj.template.shape_body)) for obj in world]
            if reference_topology is None:
                reference_topology = topology
            elif topology != reference_topology:
                raise ValueError("All worlds must have identical object topology and source label order")
            if [(v.shape, v.label) for v in self._visuals[env_id]] != [
                    (v.shape, v.label) for v in self._visuals[0]]:
                raise ValueError("World visual topology must be homogeneous")
            builder.begin_world()
            world_shapes = []
            for slot, obj in enumerate(world):
                body_start, shape_start = builder.body_count, builder.shape_count
                joint_start = builder.joint_count
                q_start, qd_start = builder.joint_coord_count, builder.joint_dof_count
                builder.add_builder(obj.template, xform=wp.transform(obj.spec.position, obj.spec.rotation_xyzw))
                self._apply(builder, obj, body_start, shape_start, qd_start)
                world_shapes.append([shape_start + i for i, flags in enumerate(obj.template.shape_flags)
                                     if flags & int(newton.ShapeFlags.COLLIDE_SHAPES)])
                if env_id == 0:
                    layouts.append(self._layout(obj, slot, body_start, shape_start,
                                                joint_start, q_start, qd_start))
            if [(a, b) for a, b, *_ in self._contact_pairs[env_id]] != [
                    (a, b) for a, b, *_ in self._contact_pairs[0]]:
                raise ValueError("Contact-pair topology must be homogeneous across worlds")
            for first, second, friction, time_constant, damping in self._contact_pairs[env_id]:
                if not world_shapes[first] or not world_shapes[second]:
                    raise ValueError("Contact-pair objects must both have colliders")
                for a in world_shapes[first]:
                    for b in world_shapes[second]:
                        builder.add_custom_values(**{
                            "mujoco:pair_world": env_id, "mujoco:pair_geom1": a, "mujoco:pair_geom2": b,
                            "mujoco:pair_condim": 3,
                            "mujoco:pair_friction": (friction, friction, 0.0, 0.0, 0.0),
                            "mujoco:pair_solref": (time_constant, damping),
                        })
            for visual in self._visuals[env_id]:
                # Parse immutable geometry once per scene; world placement is
                # applied while cloning, as for physical object templates.
                key = replace(visual, position=(0.0, 0.0, 0.0),
                              rotation_xyzw=(0.0, 0.0, 0.0, 1.0))
                if key not in visual_templates:
                    visual_templates[key] = assets.visual(key)
                builder.add_builder(visual_templates[key],
                                    xform=wp.transform(visual.position, visual.rotation_xyzw))
            if self.config.ground_plane:
                builder.add_ground_plane(cfg=builder.ShapeConfig(mu=self.config.ground_friction))
            # add_builder propagates its template gravity. The session owns it.
            builder.world_gravity[env_id] = wp.vec3(*self.config.gravity)
            builder.end_world()
        model = builder.finalize(device=self.device, requires_grad=False)
        self._frozen = True
        return SceneAssembly(model, tuple(layouts), len(self._worlds))
