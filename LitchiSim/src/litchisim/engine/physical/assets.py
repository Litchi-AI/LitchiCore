"""Private Newton construction from the physical facade's typed asset inputs.

MJCF import, convex USDA assembly, and mesh-array parsing adapted and modified
from LitChiMimic's mimickit/engines/newton_asset_builders.py at
3c8e285e48d465a6926485d13315f06ad3b1b6a1 (Apache-2.0).
See the sibling LICENSE and NOTICE.md.
"""

from __future__ import annotations

from pathlib import Path
import re
import xml.etree.ElementTree as ET

import newton
import numpy as np
import warp as wp

from .specs import ArticulationSpec, ColliderSpec, RigidSpec, VisualSpec


def mjcf_scalar_dofs(builder, source):
    """Map source scalar names through Newton's same-body D6 grouping."""
    dofs = {}
    for index, joint_type in enumerate(builder.joint_type):
        if joint_type in (newton.JointType.FIXED, newton.JointType.FREE):
            continue
        body_name = builder.body_label[builder.joint_child[index]].rsplit("/", 1)[-1]
        body = source.body(body_name).id
        start = int(source.body_jntadr[body])
        for axis in range(int(source.body_jntnum[body])):
            dofs[source.joint(start + axis).name] = builder.joint_qd_start[index] + axis
    return dofs


def new_builder():
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.default_shape_cfg.mu = 1.0
    builder.rigid_gap = 0.0
    return builder


def _resolve_mjcf_actuator_damping(builder, model):
    """Resolve authored dampratio before Newton rebuilds joint-target drives."""
    attrs = builder.custom_attributes
    bias = attrs["mujoco:actuator_biasprm"].values
    if not bias:
        return
    sources = attrs["mujoco:ctrl_source"].values
    rows = [i for i, value in enumerate(bias)
            if value[2] > 0 and sources[i] == newton.solvers.SolverMuJoCo.CtrlSource.JOINT_TARGET]
    if not rows:
        return
    by_joint = {model.joint(int(joint)).name: i
                for i, joint in enumerate(model.actuator_trnid[:, 0])
                if model.actuator_trntype[i] == 0}
    joint_names = {dof: name for name, dof in mjcf_scalar_dofs(builder, model).items()}
    for row in rows:
        dof = int(attrs["mujoco:actuator_trnid"].values[row][0])
        actuator = by_joint[joint_names[dof]]
        # This is nominal active damping; joint_damping remains mechanical.
        builder.joint_target_kd[dof] = float(-model.actuator_biasprm[actuator, 2])


def restore_mjcf_limits(solver, templates, control_mode):
    """Restore source limits after Newton's scene/actuator reordering."""
    import torch

    joints = {int(dof): i for i, dof in enumerate(solver.mjc_jnt_to_newton_dof.numpy()[0])
              if dof >= 0}
    actuators = {}
    if solver.mjc_actuator_to_newton_idx is not None:
        for i, dof in enumerate(solver.mjc_actuator_to_newton_idx.numpy()):
            if dof >= 0:
                actuators[(int(dof), True)] = i
            elif dof <= -2:
                actuators[(-int(dof) - 2, False)] = i

    def copy(field, target, source, source_index):
        value = getattr(source, field)[source_index]
        getattr(solver.mj_model, field)[target] = value
        view = wp.to_torch(getattr(solver.mjw_model, field))
        value = torch.as_tensor(value, dtype=view.dtype, device=view.device)
        if field.endswith("limited"):
            view[target] = value
        else:
            view[:, target] = value

    for template, offset in templates:
        source = getattr(template, "_mjcf_source_model", None)
        if source is None:
            continue  # Primitive/convex rigid objects have no MJCF source.
        dofs = {name: offset + dof for name, dof in mjcf_scalar_dofs(template, source).items()}
        for name, dof in dofs.items():
            copy("jnt_actfrclimited", joints[dof], source, source.joint(name).id)
        for index in range(source.nu):
            if source.actuator_trntype[index] != 0:
                continue
            name = source.joint(int(source.actuator_trnid[index, 0])).name
            position = (template.custom_attributes["mujoco:ctrl_type"].values[index]
                        == solver.CtrlType.POSITION)
            target_position = position and control_mode == "position"
            target = actuators.get((dofs[name], target_position))
            if target is None:
                continue  # Explicit none/effort modes or disabled motors.
            for field in ("actuator_forcelimited", "actuator_forcerange"):
                copy(field, target, source, index)
            if position == target_position:
                for field in ("actuator_ctrllimited", "actuator_ctrlrange"):
                    copy(field, target, source, index)


def articulation(spec: ArticulationSpec):
    import mujoco

    builder = new_builder()
    path = str(Path(spec.asset_path).resolve(strict=True))
    if Path(path).suffix != ".xml":
        raise ValueError("The physical/v1 articulation importer accepts MJCF .xml files")
    source = mujoco.MjModel.from_xml_path(path)
    for body in range(source.nbody):
        start = int(source.body_jntadr[body])
        count = int(source.body_jntnum[body])
        if count <= 1:
            continue
        types = source.jnt_type[start:start + count]
        if (not np.all(types == types[0])
                or types[0] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
                or not np.all(source.jnt_pos[start:start + count] == source.jnt_pos[start])):
            raise ValueError(
                f"{path}: body {source.body(body).name!r}: Newton's multi-axis import "
                "requires same-type scalar joints at one anchor")
    builder.add_mjcf(
        path,
        floating={"authored": None, "fixed": False, "free": True}[spec.root_mode],
        xform=wp.transform_identity(),
        override_root_xform=True,
        collapse_fixed_joints=False,
        enable_self_collisions=spec.self_collisions,
        convert_3d_hinge_to_ball_joints=False,
        ctrl_direct=False,
        legacy_margin_gap=True,
    )
    builder._mjcf_source_model = source
    _resolve_mjcf_actuator_damping(builder, builder._mjcf_source_model)
    if builder.articulation_count != 1 or builder.joint_type[0] not in (
            newton.JointType.FREE, newton.JointType.FIXED):
        raise ValueError("Each articulation asset must have one free or fixed root")
    # Newton 1.5 imports explicit noncolliding world mesh geoms as colliders.
    # Respect their authored flags without recognizing installation/task names.
    world_visuals = {
        geom.attrib["name"] for geom in ET.parse(path).findall("./worldbody/geom")
        if geom.get("name") and geom.get("contype") == "0" and geom.get("conaffinity") == "0"
    }
    for index, label in enumerate(builder.shape_label):
        if spec.visual_only:
            builder.shape_flags[index] = int(newton.ShapeFlags.VISIBLE)
        elif Path(label).name in world_visuals:
            builder.shape_flags[index] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.COLLIDE_PARTICLES)
    if spec.disable_motors:
        builder.joint_target_ke = [0.0] * len(builder.joint_target_ke)
        builder.joint_target_kd = [0.0] * len(builder.joint_target_kd)
        builder.joint_target_mode = [int(newton.JointTargetMode.NONE)] * len(builder.joint_target_mode)
    return builder


def _array(text: str, name: str, width: int = 1, dtype=float):
    match = re.search(re.escape(name) + r"\s*=\s*\[([^]]*)\]", text)
    if match is None:
        raise ValueError(f"Missing or malformed USDA array: {name}")
    values = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", match[1])
    result = np.asarray(values, dtype=dtype)
    return result if width == 1 else result.reshape(-1, width)


def _usda_mesh(path: str, texture_path: str | None, max_hull_vertices: int):
    text = Path(path).read_text(encoding="utf-8")
    counts = _array(text, "int[] faceVertexCounts", dtype=np.int32)
    indices = _array(text, "int[] faceVertexIndices", dtype=np.int32)
    vertices = _array(text, "point3f[] points", 3, np.float32)
    normals = _array(text, "normal3f[] normals", 3, np.float32)
    uvs = _array(text, "texCoord2f[] primvars:st", 2, np.float32)
    if not len(counts) or np.any(counts != 3) or len(indices) != 3 * len(counts):
        raise ValueError("USDA rigid meshes require triangular faces")
    if np.any(indices < 0) or np.any(indices >= len(vertices)):
        raise ValueError("USDA contains invalid vertex indices")
    if normals.shape != vertices.shape or uvs.shape != (len(vertices), 2):
        raise ValueError("USDA normals and texture coordinates must be per vertex")
    # The supported USDA input is Y-up; convert once at its format boundary.
    vertices = vertices[:, [0, 2, 1]]
    normals = normals[:, [0, 2, 1]]
    vertices[:, 1] *= -1.0
    normals[:, 1] *= -1.0
    texture = None if texture_path is None else str(Path(texture_path).resolve(strict=True))
    return newton.Mesh(
        vertices, indices, normals=normals, uvs=uvs,
        compute_inertia=False, is_solid=False, color=(1.0, 1.0, 1.0),
        texture=texture, roughness=0.72, metallic=0.0,
        maxhullvert=max_hull_vertices,
    )


def _mesh(path: str, texture_path: str | None = None):
    import trimesh

    source = trimesh.load(str(Path(path).resolve(strict=True)), force="mesh", process=False)
    texture = None if texture_path is None else str(Path(texture_path).resolve(strict=True))
    return newton.Mesh(
        np.asarray(source.vertices, dtype=np.float32),
        np.asarray(source.faces, dtype=np.int32).reshape(-1),
        compute_inertia=False, texture=texture,
    )


def _shape(builder, body: int, spec: ColliderSpec | VisualSpec, cfg, color):
    args = dict(body=body, cfg=cfg, color=color, label=spec.label,
                xform=wp.transform(spec.position, spec.rotation_xyzw))
    if isinstance(spec, ColliderSpec):
        args["custom_attributes"] = {
            "mujoco:geom_priority": spec.contact_priority,
            "mujoco:solref": wp.vec2(spec.contact_time_constant, spec.contact_damping_ratio),
            "mujoco:solref_mode": 1,
        }
    if spec.shape == "box":
        if any(value <= 0 for value in spec.size):
            raise ValueError("Box dimensions must be positive")
        builder.add_shape_box(**args, hx=spec.size[0] / 2, hy=spec.size[1] / 2, hz=spec.size[2] / 2)
    elif spec.shape == "sphere":
        if spec.radius <= 0:
            raise ValueError("Sphere radius must be positive")
        builder.add_shape_sphere(**args, radius=spec.radius)
    elif spec.shape in ("cylinder", "capsule"):
        if spec.radius <= 0 or spec.height <= 0:
            raise ValueError("Cylinder/capsule radius and height must be positive")
        method = builder.add_shape_cylinder if spec.shape == "cylinder" else builder.add_shape_capsule
        method(**args, radius=spec.radius, half_height=spec.height / 2)
    elif spec.shape == "ellipsoid":
        if any(value <= 0 for value in spec.size):
            raise ValueError("Ellipsoid radii must be positive")
        builder.add_shape_ellipsoid(**args, rx=spec.size[0], ry=spec.size[1], rz=spec.size[2])
    elif spec.shape == "mesh":
        mesh = _mesh(spec.asset_path)
        if isinstance(spec, ColliderSpec):
            builder.add_shape_convex_hull(**args, mesh=mesh)
        else:
            builder.add_shape_mesh(**args, mesh=mesh)
    else:
        raise ValueError(f"Unsupported physical shape: {spec.shape}")


def rigid(spec: RigidSpec):
    builder = new_builder()
    body = builder.add_body(label=spec.name, is_kinematic=spec.kinematic)
    if spec.asset_path is not None:
        if spec.colliders:
            raise ValueError("Choose a convex USDA asset or explicit colliders, not both")
        if Path(spec.asset_path).suffix not in {".usd", ".usda"}:
            raise ValueError("Rigid asset_path accepts Y-up ASCII USD; use a mesh collider for other formats")
        visual = _usda_mesh(spec.asset_path, spec.texture_path, spec.max_hull_vertices)
        builder.add_shape_mesh(
            body, mesh=visual, label=f"{spec.name}_visual",
            cfg=builder.ShapeConfig(density=0.0, has_shape_collision=False,
                                    has_particle_collision=False, is_visible=True),
        )
        hull = visual.compute_convex_hull()
        collision = newton.Mesh(hull.vertices, hull.indices, compute_inertia=True,
                               is_solid=True, maxhullvert=spec.max_hull_vertices)
        builder.add_shape_convex_hull(
            body, mesh=collision, label=f"{spec.name}_collision",
            cfg=builder.ShapeConfig(density=spec.density, mu=spec.friction,
                                    restitution=0.0, is_visible=False),
        )
    else:
        for collider in spec.colliders:
            cfg = builder.ShapeConfig(density=collider.density, mu=collider.friction,
                                      restitution=0.0, is_visible=spec.visual.asset_path is None)
            _shape(builder, body, collider, cfg, spec.visual.color)
        if spec.visual.asset_path is not None:
            builder.add_shape_mesh(
                body, mesh=_mesh(spec.visual.asset_path, spec.visual.texture_path),
                label=f"{spec.name}_visual", color=spec.visual.color,
                cfg=builder.ShapeConfig(density=0.0, has_shape_collision=False,
                                        has_particle_collision=False, is_visible=True),
            )
    if spec.mass is not None or spec.com is not None or spec.inertia is not None:
        set_inertial(builder, body, mass=spec.mass, com=spec.com, inertia=spec.inertia)
    return builder


def visual(spec: VisualSpec):
    builder = new_builder()
    cfg = builder.ShapeConfig(density=0.0, has_shape_collision=False,
                              has_particle_collision=False, is_visible=True)
    _shape(builder, -1, spec, cfg, spec.color)
    return builder


def set_inertial(builder, body: int, mass=None, com=None, inertia=None):
    if mass is not None:
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("Body mass must be finite and positive")
        old_mass = builder.body_mass[body]
        if old_mass == 0 and inertia is None:
            raise ValueError("Setting mass on an inertialess body requires explicit inertia")
        if old_mass > 0:
            builder.body_inertia[body] = builder.body_inertia[body] * (mass / old_mass)
        builder.body_mass[body] = float(mass)
        builder.body_inv_mass[body] = 1.0 / mass
    if com is not None:
        if np.shape(com) != (3,) or not np.isfinite(com).all():
            raise ValueError("Center of mass must contain three finite values")
        builder.body_com[body] = wp.vec3(*com)
    if inertia is not None:
        matrix = np.asarray(inertia, dtype=float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T):
            raise ValueError("Inertia must be a finite symmetric 3x3 matrix")
        if np.linalg.eigvalsh(matrix).min() <= 0:
            raise ValueError("Inertia must be positive definite")
        builder.body_inertia[body] = wp.mat33(*matrix.reshape(-1))
    builder.body_inv_inertia[body] = wp.inverse(builder.body_inertia[body])
