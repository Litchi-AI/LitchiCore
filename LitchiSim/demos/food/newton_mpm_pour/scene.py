"""Newton MPM liquid scene with a dynamic glass and the dual-FR3/Sharpa robot.

Single Newton model containing:
  - The dual-FR3 carrier used by ``wax_apple_cut`` (kinematic obstacle)
  - A source cup that can be scripted or simulated as a dynamic rigid mesh
  - Destination cup upright (static mesh shape, body=-1 in Z-up)
  - Water-like MPM particles that flow from the source cup into the dest cup
    and interact with the robot hand geometry

Physics coupling: ``SolverImplicitMPM`` reads ``state.body_q`` every step;
since all bodies are set up as kinematic colliders via ``setup_collider``,
their shapes form solid boundaries for the particles.

MJCF auto-detection order:
  1. MJCF_PATH env var (resolved relative to CWD if not absolute)
  2. cfg.mjcf.path
  3. Well-known project-relative default path
"""
from __future__ import annotations

import math
import os
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import warp as wp
from loguru import logger

from litchisim.engine.runner import DemoSetup
from litchisim.engine.backend.custom.particle_thermal import ParticleThermalSolver


def _rigid_model_view(model):
    """Share the rigid scene while keeping MPM particles out of XPBD.

    XPBD may write its input particle arrays during constraint iterations.
    Passing the complete model would also add gravity and sphere contacts to
    the liquid before MPM advances it. Keep the original model and its arrays
    intact; the rigid solver and collision pipeline both use this view.
    """
    rigid = copy(model)
    rigid.particle_count = 0
    rigid.particle_grid = None
    rigid.particle_max_radius = 0.0
    rigid.particle_world_start = wp.zeros_like(model.particle_world_start)
    return rigid


# ---------------------------------------------------------------------------
# Coordinate helpers  (Y-up ↔ Z-up)
# ---------------------------------------------------------------------------

def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Quaternion multiply q1 ⊗ q2, both in ``xyzw`` order."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ], dtype=np.float32)


# Basis-change quaternion: Y-up → Z-up (+90° around X, xyzw).
_Q_YUP_TO_ZUP     = np.array([ math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], dtype=np.float32)
_Q_YUP_TO_ZUP_INV = np.array([-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], dtype=np.float32)


def _yup_pose_to_zup(
    pos_yup: np.ndarray,
    quat_yup_xyzw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a Y-up ``(position, quaternion_xyzw)`` pose to Z-up.

    Position: (x, y, z)_yup → (x, -z, y)_zup.
    Rotation: q_zup = Q_M ⊗ q_yup ⊗ Q_M_inv where Q_M is +90° around X.
    """
    px, py, pz = float(pos_yup[0]), float(pos_yup[1]), float(pos_yup[2])
    pos_zup = np.array([px, -pz, py], dtype=np.float32)
    q_zup = _quat_mul(_Q_YUP_TO_ZUP,
                      _quat_mul(np.asarray(quat_yup_xyzw, np.float32), _Q_YUP_TO_ZUP_INV))
    return pos_zup, q_zup


def _quat_to_mat3(xyzw) -> np.ndarray:
    """Return a 3×3 rotation matrix from an ``xyzw`` quaternion."""
    x, y, z, w = (float(v) for v in xyzw)
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - w*z),   2*(x*z + w*y)],
        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),  2*(y*z - w*x)],
        [    2*(x*z - w*y),   2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def _apply_xform(verts: np.ndarray, pos, xyzw) -> np.ndarray:
    """Rotate then translate vertices: world_v = R @ local_v + pos."""
    R = _quat_to_mat3(xyzw)
    return (np.asarray(verts, dtype=np.float32) @ R.T
            + np.asarray(pos, dtype=np.float32)).astype(np.float32)


def _quat_nlerp_shortest(previous, target, fraction: float) -> np.ndarray:
    """Normalized shortest-path quaternion interpolation in ``xyzw`` order."""
    q0 = np.asarray(previous, dtype=np.float64)
    q1 = np.asarray(target, dtype=np.float64)
    if q0.shape != (4,) or q1.shape != (4,):
        raise ValueError("quaternion interpolation requires two length-four arrays")
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    result = (1.0 - float(fraction)) * q0 + float(fraction) * q1
    norm = float(np.linalg.norm(result))
    if not np.isfinite(result).all() or norm <= 1.0e-12:
        raise ValueError("quaternion interpolation produced an invalid rotation")
    return (result / norm).astype(np.float32)


def _temperature_to_rgb(
    temperature: np.ndarray,
    minimum: float,
    maximum: float,
) -> np.ndarray:
    """Map cold-to-hot temperatures continuously from blue through white to red."""
    span = max(float(maximum) - float(minimum), 1.0e-6)
    value = np.clip(
        (np.asarray(temperature, dtype=np.float32) - float(minimum)) / span,
        0.0,
        1.0,
    )
    return np.column_stack(
        (
            np.clip(2.0 * value, 0.0, 1.0),
            1.0 - np.abs(2.0 * value - 1.0),
            np.clip(2.0 * (1.0 - value), 0.0, 1.0),
        )
    ).astype(np.float32)


def _stratified_temperature(
    heights: np.ndarray,
    cold_temperature: float,
    hot_temperature: float,
    hot_lower_fraction: float,
) -> np.ndarray:
    """Create a sharp lower-hot / upper-cold initial temperature field."""
    z = np.asarray(heights, dtype=np.float32).reshape(-1)
    if not np.isfinite(z).all():
        raise ValueError("thermal initialization heights must be finite")
    if not 0.0 <= hot_lower_fraction <= 1.0:
        raise ValueError("sensors.thermal.hot_lower_fraction must lie in [0, 1]")
    if not math.isfinite(cold_temperature) or not math.isfinite(hot_temperature):
        raise ValueError("thermal initialization temperatures must be finite")

    temperature = np.full(z.shape, cold_temperature, dtype=np.float32)
    if z.size > 0 and hot_lower_fraction > 0.0:
        threshold = float(np.quantile(z, hot_lower_fraction))
        temperature[z <= threshold] = hot_temperature
    return temperature


def _angular_velocity_xyzw(
    previous: np.ndarray,
    current: np.ndarray,
    dt: float,
) -> np.ndarray:
    """World angular velocity taking one shortest-path quaternion difference."""
    q0 = np.asarray(previous, dtype=np.float64)
    q1 = np.asarray(current, dtype=np.float64)
    conjugate = np.array((-q0[0], -q0[1], -q0[2], q0[3]), dtype=np.float64)
    delta = _quat_mul(q1.astype(np.float32), conjugate.astype(np.float32)).astype(
        np.float64
    )
    if delta[3] < 0.0:
        delta = -delta
    vector_norm = float(np.linalg.norm(delta[:3]))
    if vector_norm <= 1.0e-12:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * math.atan2(vector_norm, float(delta[3]))
    return (delta[:3] * (angle / (vector_norm * max(dt, 1.0e-9)))).astype(
        np.float32
    )


@wp.kernel
def _apply_body_pose_drive(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_f: wp.array(dtype=wp.spatial_vector),
    target_q: wp.array(dtype=wp.transform),
    target_linear_velocity: wp.array(dtype=wp.vec3),
    target_angular_velocity: wp.array(dtype=wp.vec3),
    sample: int,
    body_id: int,
    position_stiffness: float,
    position_damping: float,
    rotation_stiffness: float,
    rotation_damping: float,
    gravity_compensation_force: float,
):
    """Apply a compliant world-frame wrench toward a target rigid pose."""
    current = body_q[body_id]
    target = target_q[sample]
    current_position = wp.transform_get_translation(current)
    target_position = wp.transform_get_translation(target)
    current_rotation = wp.transform_get_rotation(current)
    target_rotation = wp.transform_get_rotation(target)
    velocity = wp.spatial_top(body_qd[body_id])
    angular_velocity = wp.spatial_bottom(body_qd[body_id])

    force = position_stiffness * (target_position - current_position)
    force = force + position_damping * (target_linear_velocity[sample] - velocity)
    force = force + wp.vec3(0.0, 0.0, gravity_compensation_force)

    delta = target_rotation * wp.quat_inverse(current_rotation)
    sign = 1.0
    if delta[3] < 0.0:
        sign = -1.0
    vector = sign * wp.vec3(delta[0], delta[1], delta[2])
    vector_norm = wp.length(vector)
    rotation_error = wp.vec3(0.0, 0.0, 0.0)
    if vector_norm > 1.0e-8:
        angle = 2.0 * wp.atan2(vector_norm, sign * delta[3])
        rotation_error = vector * (angle / vector_norm)
    torque = rotation_stiffness * rotation_error
    torque = torque + rotation_damping * (
        target_angular_velocity[sample] - angular_velocity
    )
    body_f[body_id] = body_f[body_id] + wp.spatial_vector(force, torque)


# ---------------------------------------------------------------------------
# MJCF path resolution
# ---------------------------------------------------------------------------

_SCRIPT_DIR = Path(__file__).resolve().parent
# Search roots for relative MJCF paths (does NOT include home dir).
_SEARCH_ROOTS = [_SCRIPT_DIR.parent.parent, Path.cwd()]


def _find_path(raw: str | Path) -> Path:
    """Resolve a path: absolute → as-is; relative → try CWD-resolve first."""
    raw = Path(raw).expanduser()
    if raw.is_absolute():
        return raw
    # Resolve relative to CWD (handles ../sibling/path shell-like syntax).
    cwd_resolved = raw.resolve()
    if cwd_resolved.exists():
        return cwd_resolved
    # Fall back: prepend each search root.
    for root in _SEARCH_ROOTS:
        candidate = (root / raw).resolve()
        if candidate.exists():
            return candidate
    return cwd_resolved


def _load_robot_keyframes(path: str | Path, n_joints: int):
    """Load a YAML keyframe joint-space trajectory for the robot.

    YAML format::

        interpolation: smooth   # optional ('smooth' | 'linear'), default 'smooth'
        keyframes:
          - t: 0.0
            q: [j0, j1, ..., j_{n-1}]
          - t: 5.0
            q: [...]

    Returns a callable ``sample(t: float) -> np.ndarray`` of shape ``(n_joints,)``.
    """
    import yaml as _yaml
    with open(path) as _f:
        _data = _yaml.safe_load(_f)
    _interp = _data.get("interpolation", "smooth")
    _raw_kf = _data["keyframes"]
    _times = np.array([float(kf["t"]) for kf in _raw_kf], dtype=np.float32)
    _qs    = np.array([kf["q"] for kf in _raw_kf], dtype=np.float32)
    if _qs.shape[1] != n_joints:
        raise ValueError(
            f"robot_keyframes: each q must have {n_joints} values, "
            f"got {_qs.shape[1]} in {path}"
        )

    def _sample(t: float) -> np.ndarray:
        t = float(t)
        if t <= _times[0]:
            return _qs[0].copy()
        if t >= _times[-1]:
            return _qs[-1].copy()
        i = int(np.searchsorted(_times, t) - 1)
        frac = float((t - _times[i]) / (_times[i + 1] - _times[i]))
        if _interp == "smooth":
            frac = frac * frac * (3.0 - 2.0 * frac)
        return (_qs[i] * (1.0 - frac) + _qs[i + 1] * frac).astype(np.float32)

    return _sample


def _resolve_mjcf(mjcf_cfg: dict) -> Path | None:
    """Find the MJCF file: env var > config > well-known defaults."""
    if not bool(mjcf_cfg.get("enabled", True)):
        return None
    env = os.environ.get("MJCF_PATH")
    if env:
        p = _find_path(env)
        if p.exists():
            return p
        logger.warning("MJCF_PATH={!r} resolved to {!r} which does not exist", env, str(p))
    val = mjcf_cfg.get("path")
    if val:
        p = _find_path(val)
        if p.exists():
            return p
        logger.warning("cfg.mjcf.path={!r} resolved to {!r} which does not exist", val, str(p))
    for default in (
        "datas/franka_linkerhand_45/my_dual_arm_linker_hands_45.xml",
        "dual_franka_linker_curobo_bundle/dual_franka_linker_handcraft_fixed.xml",
        "dual_franka_linker_handcraft_fixed.xml",
    ):
        candidate = _find_path(default)
        if candidate.exists():
            return candidate
    return None


def _prepare_mounted_robot_mjcf(
    source: Path,
    robot_cfg: dict,
) -> Path:
    """Make a cached MJCF with the configured FR3 mount transforms.

    The source carrier XML is also used as a standalone playback asset and
    therefore contains its own tall support box and a different world mount.
    ``wax_apple_cut`` corrects those transforms after MuJoCo loads the file.
    Newton imports MJCF once, so apply the same corrections to a small cached
    XML before ``ModelBuilder.add_mjcf`` sees it.  Mesh paths are made absolute
    so moving only the XML does not break its authored assets.
    """
    mounts = dict(robot_cfg.get("source_mounts", {}) or {})
    if not mounts:
        return source

    tree = ET.parse(source)
    root = tree.getroot()
    for mesh in root.findall("./asset/mesh"):
        mesh_file = mesh.get("file")
        if mesh_file:
            path = Path(mesh_file).expanduser()
            if not path.is_absolute():
                path = (source.parent / path).resolve()
            mesh.set("file", str(path))

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"robot MJCF has no worldbody: {source}")

    remove_names = set(robot_cfg.get("remove_source_bodies", ("support_box",)))
    for body in list(worldbody):
        if body.tag == "body" and body.get("name") in remove_names:
            worldbody.remove(body)

    bodies = {body.get("name"): body for body in worldbody.iter("body")}
    for name, values in mounts.items():
        body = bodies.get(name)
        if body is None:
            raise ValueError(f"robot MJCF is missing mounted body {name!r}")
        position = np.asarray(values["pos"], dtype=np.float64)
        quaternion = np.asarray(
            values.get("quat_xyzw", (0.0, 0.0, 0.0, 1.0)), dtype=np.float64
        )
        if position.shape != (3,) or quaternion.shape != (4,):
            raise ValueError(f"robot.source_mounts.{name} has an invalid pose")
        quaternion /= np.linalg.norm(quaternion)
        body.set("pos", " ".join(f"{value:.17g}" for value in position))
        body.set(
            "quat",
            " ".join(f"{value:.17g}" for value in quaternion[[3, 0, 1, 2]]),
        )

    cache_path = _find_path(
        robot_cfg.get(
            "prepared_mjcf_cache",
            ".cache/litchisim/newton_mpm_pour/lemon_mounted_robot.xml",
        )
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(cache_path, encoding="utf-8", xml_declaration=True)
    logger.info("newton_mpm_pour: prepared lemon-scene robot MJCF at {}", cache_path)
    return cache_path


# ---------------------------------------------------------------------------
# Cup / particle helpers
# ---------------------------------------------------------------------------

def _load_glass_visual(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the selected Glass Cups Pack mesh, already normalized to Z-up."""
    mesh = trimesh.load(_find_path(path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"expected one glass mesh in {path}")
    return (
        np.asarray(mesh.vertices, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.int32),
        np.asarray(mesh.vertex_normals, dtype=np.float32),
    )


def _make_cup_collision_mesh(
    height: float,
    radius_top: float,
    radius_bottom: float,
    inner_radius_top: float,
    inner_radius_bottom: float,
    bottom_thickness: float,
    particle_clearance: float = 0.0,
    corner_radius: float = 0.0,
    sections: int = 48,
    sdf_backing_thickness: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight glass-shaped collider with one floor/wall surface."""
    if not (
        0.0 < inner_radius_bottom < radius_bottom
        and 0.0 < inner_radius_top < radius_top
        and 0.0 < bottom_thickness < height
    ):
        raise ValueError("invalid newton_mpm_pour cup collision profile")
    clearance = max(float(particle_clearance), 0.0)
    inner_top = inner_radius_top - clearance
    inner_bottom = inner_radius_bottom - clearance
    inner_floor = bottom_thickness + clearance
    if inner_bottom <= 0.0 or inner_top <= 0.0 or inner_floor >= height:
        raise ValueError("cup particle clearance closes the cavity")
    corner = min(
        max(float(corner_radius), 0.0),
        0.5 * inner_bottom,
        0.5 * (height - inner_floor),
    )
    backing = max(float(sdf_backing_thickness), 0.0)
    outer_floor = min(0.0, inner_floor - backing) if backing > 0.0 else 0.0
    collision_radius_bottom = max(radius_bottom, inner_bottom + backing)
    collision_radius_top = max(radius_top, inner_top + backing)
    profile = [
        [0.0, outer_floor],
        [collision_radius_bottom, outer_floor],
        [collision_radius_top, height],
        [inner_top, height],
    ]
    if corner > 0.0:
        profile.extend(
            [
                [inner_bottom, inner_floor + corner],
                [inner_bottom - corner, inner_floor],
            ]
        )
    else:
        profile.append([inner_bottom, inner_floor])
    profile.append([0.0, inner_floor])
    mesh = trimesh.creation.revolve(
        np.asarray(profile, dtype=np.float64), sections=int(sections)
    )
    if not mesh.is_watertight:
        raise ValueError("generated newton_mpm_pour cup collider is not watertight")
    return (
        np.asarray(mesh.vertices, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.int32),
    )


def _add_kinematic_cup(
    builder,
    verts_local: np.ndarray,
    faces: np.ndarray,
    init_pos_zup: np.ndarray,
    init_quat_xyzw: np.ndarray,
    particle_mu: float = 0.0,
    rigid_mu: float = 0.3,
    is_dynamic: bool = False,
    rigid_verts_local: np.ndarray | None = None,
    rigid_faces: np.ndarray | None = None,
) -> int:
    """Add a cup body.  Returns the body index.

    When ``is_dynamic=True`` the body is given physical mass (via shape density)
    and rigid-shape-collision so that a robot arm can push it.  When False the
    body is massless and MPM-only (original kinematic behaviour).
    """
    import newton

    qx, qy, qz, qw = (float(value) for value in init_quat_xyzw)
    body_idx = builder.add_body(
        xform=wp.transform(
            wp.vec3(float(init_pos_zup[0]), float(init_pos_zup[1]), float(init_pos_zup[2])),
            wp.quat(qx, qy, qz, qw),
        ),
        label="source_cup",
    )
    newton_mesh = newton.Mesh(
        vertices=verts_local.tolist(),
        indices=faces.flatten().tolist(),
        # density on a hollow (is_solid=False) surface mesh yields zero volume,
        # so mass computation is unreliable.  We set mass explicitly after
        # model.finalize() instead.
        compute_inertia=False,
        is_solid=True,
    )
    builder.add_shape_mesh(
        body=body_idx,
        mesh=newton_mesh,
        cfg=newton.ModelBuilder.ShapeConfig(
            # Fluid contact must remain frictionless.  Reusing the glass's
            # rigid-contact coefficient here can statically lock a shallow
            # water layer to the wall when the cup is only slightly past
            # horizontal.
            mu=particle_mu,
            has_particle_collision=True,
            # The MPM-only backing may extend outside the visible glass and
            # must never participate in table/robot rigid contacts.
            has_shape_collision=False,
        ),
    )
    if is_dynamic:
        if rigid_verts_local is None or rigid_faces is None:
            raise ValueError("a dynamic cup requires exact rigid collision geometry")
        rigid_mesh = newton.Mesh(
            vertices=rigid_verts_local.tolist(),
            indices=rigid_faces.flatten().tolist(),
            compute_inertia=False,
            is_solid=True,
        )
        builder.add_shape_mesh(
            body=body_idx,
            mesh=rigid_mesh,
            cfg=newton.ModelBuilder.ShapeConfig(
                # This separate exact surface is used only by XPBD, so robot
                # fingers and the table still get realistic glass friction.
                mu=rigid_mu,
                has_particle_collision=False,
                has_shape_collision=True,
            ),
        )
    return body_idx


def _add_static_cup(builder, verts_world: np.ndarray, faces: np.ndarray,
                    particle_mu: float = 0.0, *, separate_collider: bool = False) -> int:
    """Add a stationary world-space cup, optionally isolated from static meshes."""
    import newton

    body = -1
    if separate_collider:
        # Newton combines body=-1 shapes into one mesh before computing SDF
        # signs. Coincident cup-bottom/table-top faces have opposing normals.
        # An independent fixed body keeps those surfaces in separate colliders
        # without changing the world-space vertices or adding motion DOFs.
        body = builder.add_link(
            xform=wp.transform_identity(), mass=0.0, lock_inertia=True,
            is_kinematic=True, label="dest_cup_fixed",
        )
        joint = builder.add_joint_fixed(-1, body, label="dest_cup_fixed_joint")
        builder.add_articulation([joint], label="dest_cup_fixed_articulation")

    newton_mesh = newton.Mesh(
        vertices=verts_world.tolist(),
        indices=faces.flatten().tolist(),
        compute_inertia=False,
        is_solid=True,
    )
    builder.add_shape_mesh(
        body=body,
        mesh=newton_mesh,
        cfg=newton.ModelBuilder.ShapeConfig(
            mu=particle_mu,
            has_particle_collision=True,
            has_shape_collision=False,
        ),
    )
    return body


def _add_external_destination_cup(
    builder,
    verts_local: np.ndarray,
    faces: np.ndarray,
    init_pos_zup: np.ndarray,
    init_quat_xyzw: np.ndarray,
    particle_mu: float = 0.0,
) -> int:
    """Add an independently pose-driven destination boundary for MPM.

    The rigid receiver remains owned by the external rigid simulator. This
    body is massless and exists only so MPM can distinguish its collider,
    interpolate its measured pose, and report its liquid reaction impulse.
    """
    import newton

    qx, qy, qz, qw = (float(value) for value in init_quat_xyzw)
    body = builder.add_body(
        xform=wp.transform(
            wp.vec3(*(float(value) for value in init_pos_zup)),
            wp.quat(qx, qy, qz, qw),
        ),
        label="destination_cup_external",
    )
    mesh = newton.Mesh(
        vertices=verts_local.tolist(),
        indices=faces.flatten().tolist(),
        compute_inertia=False,
        is_solid=True,
    )
    builder.add_shape_mesh(
        body=body,
        mesh=mesh,
        cfg=newton.ModelBuilder.ShapeConfig(
            mu=particle_mu,
            has_particle_collision=True,
            has_shape_collision=False,
        ),
    )
    return body


def _emit_in_cup_local(
    builder,
    cup_pos_zup,
    cup_xyzw,
    cup_height: float,
    cup_inner_radius_top: float,
    cup_inner_radius_bottom: float,
    cup_bottom_thickness: float,
    local_z_lo: float,
    local_z_hi: float,
    grid_spacing: float,
    mass: float,
    radius: float,
    margin: float = 0.002,
    seed: int = 42,
) -> int:
    """Emit particles inside the cup's LOCAL Z-up cavity, then transform to world.

    Particles are placed on a 3-D grid clipped to the inner cone geometry.
    """
    def _r_inner(z: float) -> float:
        t = np.clip(
            (z - cup_bottom_thickness) / (cup_height - cup_bottom_thickness),
            0.0,
            1.0,
        )
        return cup_inner_radius_bottom + (
            cup_inner_radius_top - cup_inner_radius_bottom
        ) * float(t)

    z_lo = max(float(local_z_lo), cup_bottom_thickness + margin)
    z_hi = min(float(local_z_hi), cup_height - 0.003)
    r_max = _r_inner(z_hi)

    xs = np.arange(-r_max, r_max + grid_spacing * 0.5, grid_spacing)
    ys = np.arange(-r_max, r_max + grid_spacing * 0.5, grid_spacing)
    zs = np.arange(z_lo,   z_hi  + grid_spacing * 0.5, grid_spacing)

    rng = np.random.default_rng(seed)
    pts_local: list[list[float]] = []
    for z in zs:
        r_lim = _r_inner(z) - margin
        if r_lim <= 0:
            continue
        for x in xs:
            for y in ys:
                if x*x + y*y <= r_lim * r_lim:
                    jit = (rng.random(3) - 0.5) * grid_spacing * 0.16
                    pts_local.append([float(x) + jit[0], float(y) + jit[1],
                                      float(z) + jit[2]])

    if not pts_local:
        logger.warning(
            "newton_mpm_pour: no particles fit inside cup cavity — "
            "check geometry / grid_spacing / margin"
        )
        return 0

    pts_local_np = np.array(pts_local, dtype=np.float32)
    pts_world = _apply_xform(pts_local_np, cup_pos_zup, cup_xyzw)
    n = len(pts_world)

    builder.add_particles(
        pos=pts_world.tolist(),
        vel=np.zeros_like(pts_world).tolist(),
        mass=[mass] * n,
        radius=[radius] * n,
    )
    return n


# ---------------------------------------------------------------------------
# Main scene builder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PourReadout:
    """Demo-local state access; returned arrays are borrowed, not snapshots."""

    model: Any
    state: Callable[[], Any]
    thermal_sensor: ParticleThermalSolver | None
    source_particle_count: int
    destination_particle_count: int
    source_cup_body: int
    destination_cup_body: int
    reset: Callable[[], None] = lambda: None
    coupling_readout: Callable[[], dict] = lambda: {
        "source": {
            "linear_impulse_world_ns": np.zeros(3),
            "angular_impulse_about_world_origin_nms": np.zeros(3),
            "impulse_sample_count": 0,
        },
        "destination": {
            "linear_impulse_world_ns": np.zeros(3),
            "angular_impulse_about_world_origin_nms": np.zeros(3),
            "impulse_sample_count": 0,
        },
    }
    coupling_device_views: Callable[[], dict] = lambda: {}
    numerical_diagnostics: Callable[[], dict] = lambda: {"valid_csr_prefix": False}
    stirrer_body: int = -1
    hand_motion: Any = None


def build(cfg: dict, *, motion=None, live_hand=None) -> DemoSetup:
    """Build the newton_mpm_pour demo from the given config dict."""
    import newton
    from newton.solvers import SolverImplicitMPM
    from demos.food.newton_mpm_pour.volume_recovery import make_mpm_solver, volume_recovery_diagnostics
    from litchisim.engine.backend.mpm import BatchedImpulseReducer

    from litchisim.engine.backend.custom.device import cuda_device

    cuda_device(wp.get_device())
    sim_cfg = cfg.get("sim", {})
    frame_dt  = float(sim_cfg.get("dt", 1.0 / 60.0))
    substeps  = int(sim_cfg.get("substeps", 4))
    duration  = float(sim_cfg.get("duration", 5.0))
    sub_dt    = frame_dt / substeps

    cups_cfg = cfg.get("cups", {})
    src_c    = cups_cfg.get("source", {})
    dst_c    = cups_cfg.get("dest",   {})
    visual_c = cups_cfg.get("visual", {})
    collision_c = cups_cfg.get("collision", {})
    scene_cfg = cfg.get("scene", {}) or {}
    robot_cfg = cfg.get("robot", {}) or {}
    is_dynamic = bool(src_c.get("dynamic", False))
    external_cup_pose = bool(src_c.get("external_pose", False))
    if is_dynamic and external_cup_pose:
        raise ValueError("cups.source.dynamic and external_pose are mutually exclusive")
    external_destination_pose = bool(dst_c.get("external_pose", False))

    fluid_cfg       = cfg.get("fluid", {})
    from demos.food.newton_mpm_pour.quadrature import validate_valid_csr_prefix_config
    valid_csr_prefix = validate_valid_csr_prefix_config(fluid_cfg)
    voxel_size      = float(fluid_cfg.get("voxel_size", 0.006))
    viscosity       = float(fluid_cfg.get("viscosity", 10.0))
    young_modulus   = float(fluid_cfg.get("young_modulus", 5000.0))
    poisson_ratio   = float(fluid_cfg.get("poisson_ratio", 0.45))
    tensile_yield   = float(fluid_cfg.get("tensile_yield_ratio", 1.0))
    yield_stress    = float(fluid_cfg.get("yield_stress", 0.0))
    hardening_rate  = float(fluid_cfg.get("hardening_rate", 1.0))
    softening_rate  = float(fluid_cfg.get("softening_rate", 1.0))
    if not all(np.isfinite(value) and value >= 0.0
               for value in (hardening_rate, softening_rate)):
        raise ValueError("fluid hardening_rate and softening_rate must be finite and non-negative")
    mpm_friction    = float(fluid_cfg.get("mpm_friction", 0.0))   # per-particle MPM friction (default 0.5 in Newton — must override for liquid)
    requested_collider_velocity_mode = str(
        fluid_cfg.get("collider_velocity_mode", "auto")
    )
    if requested_collider_velocity_mode == "auto":
        # A dynamic body already carries the XPBD-computed velocity.  The
        # legacy kinematic mode instead needs pose differencing because its
        # body_q is prescribed directly while body_qd remains zero.
        collider_velocity_mode = "forward" if is_dynamic else "backward"
    else:
        collider_velocity_mode = requested_collider_velocity_mode
    if collider_velocity_mode not in {"forward", "backward"}:
        raise ValueError(
            "fluid.collider_velocity_mode must be auto, forward, or backward"
        )
    collider_friction = float(fluid_cfg.get("collider_friction", 0.0))
    if collider_friction < 0.0:
        raise ValueError("fluid.collider_friction must be non-negative")
    grid_type        = str(fluid_cfg.get("grid_type", "sparse"))
    transfer_scheme  = str(fluid_cfg.get("transfer_scheme", "apic"))
    integration_scheme = str(fluid_cfg.get("integration_scheme", "gimp"))
    velocity_basis   = str(fluid_cfg.get("velocity_basis", "Q1"))
    strain_basis     = str(fluid_cfg.get("strain_basis", "P1d"))
    warmstart_mode   = fluid_cfg.get("warmstart_mode", "auto")
    if warmstart_mode not in ("none", "auto", "particles", "grid", "smoothed"):
        raise ValueError("fluid.warmstart_mode must be none, auto, particles, grid, or smoothed")
    collider_basis   = fluid_cfg.get("collider_basis", "S2")
    if collider_basis not in ("Q1", "S2", "pic", "pic8", "pic27"):
        raise ValueError("fluid.collider_basis must be Q1, S2, pic, pic8, or pic27")
    critical_fraction = float(fluid_cfg.get("critical_fraction", 0.0))
    project_outside  = bool(fluid_cfg.get("project_outside", True))
    max_iterations  = int(fluid_cfg.get("max_iterations", 50))
    tolerance       = float(fluid_cfg.get("tolerance", 1e-5))

    p_cfg     = cfg.get("particles", {})
    p_density = float(p_cfg.get("density", 1000.0))
    p_radius  = float(p_cfg.get("radius", 0.004))

    # ---- pour motion ----
    from litchisim.engine.motion import load_motion
    _default_motion = str(_SCRIPT_DIR / "motion" / "pour.yaml")
    motion_path = cfg.get("motion", {}).get("path") or _default_motion
    hand_motion = None
    if "cradle" in cfg.get("motion", {}):
        from .cradle import CradleMotion
        if motion is not None or is_dynamic or external_cup_pose or cfg["motion"].get("path"):
            raise ValueError("a fixed cradle must be the only source of cup motion")
        if "hand" in cfg["motion"]:
            from .cup_hand import HandMotion
            hand_motion = motion = HandMotion(cfg) if live_hand is None else live_hand
        else:
            motion = CradleMotion(**cfg["motion"]["cradle"])
    pour_motion = load_motion(motion_path) if motion is None else motion
    logger.info("newton_mpm_pour: pour motion source = {}", motion_path if motion is None else type(motion).__name__)

    # ---- source cup initial pose from motion at t=0 (Y-up → Z-up) ----
    pos0_yup, quat0_yup = pour_motion.sample(0.0)
    pos0_zup, quat0_zup_xyzw = _yup_pose_to_zup(pos0_yup, quat0_yup)

    # Optional world-space offset applied to ALL source cup positions (and particles).
    # Use to shift the pour scene away from the robot mesh.
    _pour_offset = np.array(
        cfg.get("motion", {}).get("offset_zup", [0.0, 0.0, 0.0]), dtype=np.float32
    )
    pos0_zup = pos0_zup + _pour_offset
    if is_dynamic or external_cup_pose:
        # A dynamic or externally coupled cup is not initialized from the
        # legacy prescribed animation.
        # Let the config place it upright on the lemon-scene work surface.
        pos0_zup = np.asarray(
            src_c.get("init_pos_zup", pos0_zup), dtype=np.float32
        )
        quat0_zup_xyzw = np.asarray(
            src_c.get("init_quat_xyzw", (0.0, 0.0, 0.0, 1.0)),
            dtype=np.float32,
        )
        quat0_zup_xyzw /= np.linalg.norm(quat0_zup_xyzw)
    logger.info("newton_mpm_pour: source cup t=0 pos_zup={}", pos0_zup.round(4))

    # ---- matched visual and collision geometry ----
    # Both vessels use the same selected Pint Glass mesh from the downloaded
    # pack.  Physics uses a low-polygon profile measured from that asset; its
    # bottom, rounded inner corner, and side wall are one watertight collider.
    cup_h = float(collision_c.get("height", src_c.get("height", 0.14)))
    cup_rt = float(collision_c.get("radius_top", src_c.get("radius_top", 0.0398)))
    cup_rb = float(collision_c.get("radius_bottom", src_c.get("radius_bot", 0.0265)))
    legacy_wall = float(src_c.get("wall", 0.002))
    cup_inner_rt = float(collision_c.get("inner_radius_top", cup_rt - legacy_wall))
    cup_inner_rb = float(collision_c.get("inner_radius_bottom", cup_rb - legacy_wall))
    cup_bottom = float(collision_c.get("bottom_thickness", legacy_wall))
    cup_clearance = float(collision_c.get("particle_clearance", 0.0))
    cup_corner = float(collision_c.get("corner_radius", 0.0))
    src_mu    = float(src_c.get("mu",         0.3))
    # When True the cup has mass and rigid contact; otherwise the pour YAML
    # prescribes its kinematic pose exactly.

    src_collision_vertices, src_collision_faces = _make_cup_collision_mesh(
        height=cup_h,
        radius_top=cup_rt,
        radius_bottom=cup_rb,
        inner_radius_top=cup_inner_rt,
        inner_radius_bottom=cup_inner_rb,
        bottom_thickness=cup_bottom,
        particle_clearance=cup_clearance,
        corner_radius=cup_corner,
        sections=int(collision_c.get("sections", src_c.get("sections", 48))),
        sdf_backing_thickness=float(
            collision_c.get("sdf_backing_thickness", 0.0)
        ),
    )
    src_rigid_collision_vertices = None
    src_rigid_collision_faces = None
    if is_dynamic:
        # Exact outer glass for rigid contact. The separate MPM shape above
        # retains its thick SDF backing so water cannot tunnel through a wall
        # thinner than the fluid grid.
        src_rigid_collision_vertices, src_rigid_collision_faces = _make_cup_collision_mesh(
            height=cup_h,
            radius_top=cup_rt,
            radius_bottom=cup_rb,
            inner_radius_top=cup_inner_rt,
            inner_radius_bottom=cup_inner_rb,
            bottom_thickness=cup_bottom,
            particle_clearance=0.0,
            corner_radius=cup_corner,
            sections=int(collision_c.get("sections", src_c.get("sections", 48))),
            sdf_backing_thickness=0.0,
        )
    glass_vertices, glass_faces, glass_normals = _load_glass_visual(
        visual_c.get("asset", "data/runtime/newton_mpm_pour/pint_glass.glb")
    )
    glass_color_values = visual_c.get("color", [0.72, 0.90, 0.96, 0.28])
    glass_color = tuple(float(value) for value in glass_color_values)

    dst_pos_zup = np.asarray(dst_c.get("pos_zup", [0.20, 0.0, 0.0]), dtype=np.float32)
    dst_quat_xyzw = np.asarray(
        dst_c.get("init_quat_xyzw", (0.0, 0.0, 0.0, 1.0)), dtype=np.float32
    )
    if dst_pos_zup.shape != (3,) or dst_quat_xyzw.shape != (4,):
        raise ValueError("cups.dest pose must contain position[3] and quaternion_xyzw[4]")
    dst_quat_norm = float(np.linalg.norm(dst_quat_xyzw))
    if not np.isfinite(dst_pos_zup).all() or not np.isfinite(dst_quat_xyzw).all() \
            or dst_quat_norm <= 1.0e-12:
        raise ValueError("cups.dest pose must be finite with a nonzero quaternion")
    dst_quat_xyzw = dst_quat_xyzw / dst_quat_norm
    dst_collision_vertices = src_collision_vertices.copy()
    dst_collision_faces = src_collision_faces.copy()
    # Static destinations use pre-transformed world vertices. Externally
    # coupled destinations use the same arrays only for their initial visual.
    dst_collision_world = _apply_xform(
        dst_collision_vertices, dst_pos_zup, dst_quat_xyzw
    )
    dst_visual_world = _apply_xform(
        glass_vertices, dst_pos_zup, dst_quat_xyzw
    )

    # ---- build Newton model ----
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)

    # MPM custom attributes MUST be registered before adding any particles.
    SolverImplicitMPM.register_custom_attributes(builder)

    # Source cup: kinematic body added FIRST → body index 0.
    src_cup_body = _add_kinematic_cup(
        builder, src_collision_vertices, src_collision_faces,
        init_pos_zup=pos0_zup, init_quat_xyzw=quat0_zup_xyzw,
        particle_mu=collider_friction, rigid_mu=src_mu, is_dynamic=is_dynamic,
        rigid_verts_local=src_rigid_collision_vertices,
        rigid_faces=src_rigid_collision_faces,
    )
    logger.info("newton_mpm_pour: source cup body index = {}", src_cup_body)

    separate_dest_collider = dst_c.get("separate_collider", False)
    if not isinstance(separate_dest_collider, bool):
        raise ValueError("cups.dest.separate_collider must be a boolean")
    if external_destination_pose and not separate_dest_collider:
        raise ValueError(
            "cups.dest.external_pose requires separate_collider so its MPM "
            "impulses and measured motion remain independent"
        )
    dest_cup_body = -1
    # Preserve the legacy static-body path unless isolation is requested.
    if not separate_dest_collider:
        dest_cup_body = _add_static_cup(
            builder,
            dst_collision_world,
            dst_collision_faces,
            particle_mu=collider_friction,
        )
    second = cups_cfg.get("second")
    if second is not None:
        second = np.asarray(second, dtype=np.float32)
        if second.shape != (3,) or not np.isfinite(second).all():
            raise ValueError("cups.second must be a finite XYZ position")
        if separate_dest_collider or external_destination_pose:
            raise ValueError("split pouring uses fixed receivers")
        if np.linalg.norm((second - dst_pos_zup)[:2]) < 2 * cup_rt:
            raise ValueError("fixed receiving cups must be laterally disjoint")
        _add_static_cup(builder, dst_collision_vertices + second,
                        dst_collision_faces, particle_mu=collider_friction)
    logger.info("newton_mpm_pour: dest cup world Z=[{:.3f}, {:.3f}]",
                dst_collision_world[:, 2].min(), dst_collision_world[:, 2].max())

    # ---- wax_apple_cut robot (kinematic collider + exact visual) ----
    mjcf_path = _resolve_mjcf(cfg.get("mjcf", {}))
    robot_loaded  = False
    n_robot_bodies = 0
    mjcf_robot_coord_count = 0
    robot_kinematics = None
    sharpa_contact_bindings: list[tuple[int, str, str]] = []
    exact_robot_visual = bool(
        (robot_cfg.get("exact_robot_visual", {}) or {}).get("enabled", False)
    )
    if mjcf_path is not None and mjcf_path.exists():
        if bool(robot_cfg.get("apply_source_mounts", False)):
            mjcf_path = _prepare_mounted_robot_mjcf(mjcf_path, robot_cfg)
        logger.info("newton_mpm_pour: loading robot MJCF from {}", mjcf_path)
        _mjcf_base_pos = cfg.get("mjcf", {}).get("base_pos")
        _mjcf_xform = None
        if _mjcf_base_pos is not None:
            _mjcf_xform = wp.transform(
                (float(_mjcf_base_pos[0]), float(_mjcf_base_pos[1]), float(_mjcf_base_pos[2])),
                wp.quat_identity(),
            )
            logger.info("newton_mpm_pour: robot base_pos override → {}", _mjcf_base_pos)
        _robot_shape_start = len(builder.shape_flags)
        builder.add_mjcf(
            source=str(mjcf_path),
            xform=_mjcf_xform,
            override_root_xform=_mjcf_xform is not None,
            # wax_apple_cut renders authored DAE arm meshes and the official
            # Sharpa hand. Keep the MJCF's lower-resolution meshes for contact.
            parse_visuals=not exact_robot_visual,
            parse_meshes=True,
            parse_sites=False,
            enable_self_collisions=False,
            collapse_fixed_joints=False,
            verbose=False,
        )
        mjcf_robot_coord_count = builder.joint_coord_count - 7
        if not bool(robot_cfg.get("particle_collision", False)):
            for _shape_id in range(_robot_shape_start, len(builder.shape_flags)):
                builder.shape_flags[_shape_id] &= ~newton.ShapeFlags.COLLIDE_PARTICLES
            logger.info(
                "newton_mpm_pour: disabled MPM rasterization for {} robot shapes; "
                "rigid robot-cup contact remains enabled",
                len(builder.shape_flags) - _robot_shape_start,
            )
        exact_sharpa_contact = bool(
            (robot_cfg.get("exact_sharpa_contact", {}) or {}).get("enabled", False)
        )
        if exact_robot_visual or exact_sharpa_contact:
            from demos.food.wax_apple_cut.dual_sharpa import (
                DualFr3SharpaKinematics,
            )

            robot_kinematics = DualFr3SharpaKinematics(robot_cfg)
        if exact_robot_visual:
            logger.info(
                "newton_mpm_pour: using {} exact dual-FR3/Sharpa robot visual parts",
                len(robot_kinematics.all_visual_parts),
            )
        if exact_sharpa_contact:
            # Replace the hidden Linker left hand contacts from the carrier
            # with the same official Sharpa distal/tactile meshes used by
            # wax_apple_cut. Its physics task uses hand-only contact too,
            # which avoids broad-phase work on a static carrier far from water.
            _contact_cfg = robot_cfg.get("exact_sharpa_contact", {}) or {}
            _disabled_carrier_shapes = 0
            _hand_only_contact = bool(_contact_cfg.get("hand_only", True))
            _imported_robot_shape_ids = list(
                range(_robot_shape_start, len(builder.shape_flags))
            )
            for _shape_id in _imported_robot_shape_ids:
                _body_id = builder.shape_body[_shape_id]
                _body_label = builder.body_label[_body_id] or ""
                if _hand_only_contact or "/L_" in _body_label:
                    if builder.shape_flags[_shape_id] & newton.ShapeFlags.COLLIDE_SHAPES:
                        _disabled_carrier_shapes += 1
                    builder.shape_flags[_shape_id] &= ~newton.ShapeFlags.COLLIDE_SHAPES

            _contact_mu = float(_contact_cfg.get("mu", 1.0))
            _hand_parts: list[tuple[str, str, object, np.ndarray, np.ndarray]] = []
            _collision_poses = robot_kinematics.hand_collision_poses()
            for _part in robot_kinematics.collision_parts:
                _position, _quaternion = _collision_poses[_part.name]
                _hand_parts.append(
                    ("collision", _part.name, _part, _position, _quaternion)
                )
            _tactile_poses = robot_kinematics.tactile_poses()
            for _finger, _part in robot_kinematics.tactile_parts.items():
                _position, _quaternion = _tactile_poses[_finger]
                _hand_parts.append(
                    ("tactile", _finger, _part, _position, _quaternion)
                )

            _sharpa_shape_ids: list[int] = []
            for _kind, _key, _part, _position, _quaternion in _hand_parts:
                _body_id = builder.add_body(
                    xform=wp.transform(
                        wp.vec3(*np.asarray(_position, dtype=np.float32)),
                        wp.quat(
                            float(_quaternion[1]),
                            float(_quaternion[2]),
                            float(_quaternion[3]),
                            float(_quaternion[0]),
                        ),
                    ),
                    mass=0.0,
                    is_kinematic=True,
                    label=f"lemon_sharpa_{_kind}_{_key}",
                )
                _mesh = newton.Mesh(
                    vertices=np.asarray(_part.vertices, dtype=np.float32).tolist(),
                    indices=np.asarray(_part.faces, dtype=np.int32).flatten().tolist(),
                    compute_inertia=False,
                    is_solid=True,
                )
                _shape_id = builder.add_shape_mesh(
                    body=_body_id,
                    mesh=_mesh,
                    cfg=newton.ModelBuilder.ShapeConfig(
                        density=0.0,
                        mu=_contact_mu,
                        gap=float(_contact_cfg.get("gap", 0.0001)),
                        has_particle_collision=False,
                        has_shape_collision=True,
                        is_visible=False,
                    ),
                )
                sharpa_contact_bindings.append((_body_id, _kind, _key))
                _sharpa_shape_ids.append(_shape_id)

            # Kinematic hand pieces should contact the glass, not one another
            # or the carrier arm that drives their poses.
            for _i, _shape_a in enumerate(_sharpa_shape_ids):
                for _shape_b in _sharpa_shape_ids[_i + 1 :]:
                    builder.add_shape_collision_filter_pair(_shape_a, _shape_b)
                for _shape_b in _imported_robot_shape_ids:
                    builder.add_shape_collision_filter_pair(_shape_a, _shape_b)
            logger.info(
                "newton_mpm_pour: exact Sharpa contact enabled — {} meshes, "
                "{} carrier shapes disabled",
                len(_sharpa_shape_ids),
                _disabled_carrier_shapes,
            )

        n_robot_bodies = builder.body_count - 1  # subtract the source cup body
        robot_loaded = True
        logger.info(
            "newton_mpm_pour: loaded {} robot/contact bodies and {} MJCF coordinates",
            n_robot_bodies,
            mjcf_robot_coord_count,
        )
    elif not bool(cfg.get("mjcf", {}).get("enabled", True)):
        logger.info("newton_mpm_pour: robot MJCF disabled for this scene")
    else:
        logger.warning(
            "newton_mpm_pour: no MJCF found; robot will not be present. "
            "Set MJCF_PATH env var or cfg.mjcf.path"
        )

    # Add the fixed receiver after existing robot bodies/joints so their body
    # indices and generalized-coordinate offsets retain their original values.
    if separate_dest_collider:
        if external_destination_pose:
            dest_cup_body = _add_external_destination_cup(
                builder,
                dst_collision_vertices,
                dst_collision_faces,
                dst_pos_zup,
                dst_quat_xyzw,
                particle_mu=collider_friction,
            )
        else:
            dest_cup_body = _add_static_cup(
                builder, dst_collision_world, dst_collision_faces,
                particle_mu=collider_friction, separate_collider=True,
            )

    stirrer = cfg.get("stirrer")
    stirrer_body = -1
    if stirrer is not None:
        from .stirrer import motion as stir_motion, paddle
        if external_destination_pose or second is not None or "cradle" not in cfg["motion"]:
            raise ValueError("stirrer requires a fixed receiver and a cradle")
        stirrer_mesh = paddle()
        stirrer_initial = stir_motion(0., dst_pos_zup, **stirrer)
        stirrer_body = builder.add_body(
            xform=wp.transform(wp.vec3(*stirrer_initial[:3]), wp.quat_identity()),
            label="stirrer",
        )
        builder.add_shape_mesh(
            body=stirrer_body,
            mesh=newton.Mesh(vertices=stirrer_mesh.vertices.tolist(),
                             indices=stirrer_mesh.faces.flatten().tolist(),
                             compute_inertia=False, is_solid=True),
            cfg=newton.ModelBuilder.ShapeConfig(
                mu=.04, has_particle_collision=True, has_shape_collision=False),
        )

    # ---- lemon-scene work table ----
    table_cfg = scene_cfg.get("table", {}) or {}
    table_vertices_world: np.ndarray | None = None
    table_faces: np.ndarray | None = None
    if bool(table_cfg.get("enabled", False)):
        table_center = np.asarray(
            table_cfg.get("center", (0.0025, 0.031, -0.05)), dtype=np.float32
        )
        table_size = np.asarray(
            table_cfg.get("size", (1.0, 1.15, 0.10)), dtype=np.float32
        )
        if table_center.shape != (3,) or table_size.shape != (3,) or np.any(table_size <= 0.0):
            raise ValueError("scene.table center/size must be positive XYZ triples")
        table_mu = float(table_cfg.get("mu", 0.8))
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(*table_center), wp.quat_identity()),
            hx=0.5 * float(table_size[0]),
            hy=0.5 * float(table_size[1]),
            hz=0.5 * float(table_size[2]),
            cfg=newton.ModelBuilder.ShapeConfig(
                mu=table_mu,
                has_particle_collision=True,
                has_shape_collision=True,
            ),
            label="work_table",
        )
        table_mesh = trimesh.creation.box(extents=table_size)
        table_mesh.apply_translation(table_center)
        table_vertices_world = np.asarray(table_mesh.vertices, dtype=np.float32)
        table_faces = np.asarray(table_mesh.faces, dtype=np.int32)

    # ---- liquid particles ----
    grid_spacing = float(p_cfg.get("grid_spacing", 0.009))
    p_local_z_lo = float(p_cfg.get("local_z_lo", cup_bottom + 0.003))
    p_local_z_hi = float(p_cfg.get("local_z_hi", cup_h * 0.75))
    p_margin     = float(p_cfg.get("margin", 0.002))
    represented_volume = (2.0 * p_radius) ** 3
    sampled_volume = grid_spacing**3
    volume_ratio = represented_volume / sampled_volume
    if not math.isclose(volume_ratio, 1.0, rel_tol=0.02, abs_tol=1.0e-9):
        raise ValueError(
            "particles.radius is inconsistent with particles.grid_spacing: "
            f"8*r^3 / spacing^3 = {volume_ratio:.3f}; set radius=spacing/2"
        )
    p_mass = represented_volume * p_density

    n_particles = _emit_in_cup_local(
        builder,
        cup_pos_zup=pos0_zup,
        cup_xyzw=quat0_zup_xyzw,
        cup_height=cup_h,
        cup_inner_radius_top=cup_inner_rt - cup_clearance,
        cup_inner_radius_bottom=cup_inner_rb - cup_clearance,
        cup_bottom_thickness=cup_bottom + cup_clearance,
        local_z_lo=p_local_z_lo,
        local_z_hi=p_local_z_hi,
        grid_spacing=grid_spacing,
        mass=p_mass,
        radius=p_radius,
        margin=p_margin,
        seed=int(p_cfg.get("seed", 42)),
    )

    source_particle_count = n_particles
    destination_particle_count = 0
    destination_fill = p_cfg.get("destination_fill")
    if destination_fill is not None:
        destination_particle_count = _emit_in_cup_local(
            builder,
            cup_pos_zup=dst_pos_zup,
            cup_xyzw=(0.0, 0.0, 0.0, 1.0),
            cup_height=cup_h,
            cup_inner_radius_top=cup_inner_rt - cup_clearance,
            cup_inner_radius_bottom=cup_inner_rb - cup_clearance,
            cup_bottom_thickness=cup_bottom + cup_clearance,
            local_z_lo=float(destination_fill.get("local_z_lo", p_local_z_lo)),
            local_z_hi=float(destination_fill.get("local_z_hi", p_local_z_hi)),
            grid_spacing=grid_spacing,
            mass=p_mass,
            radius=p_radius,
            margin=p_margin,
            seed=int(destination_fill.get("seed", int(p_cfg.get("seed", 42)) + 1)),
        )
        n_particles += destination_particle_count

    # A ground plane remains available for the legacy kinematic pour. The
    # robot scene uses the finite lemon-scene table whose top is exactly Z=0.
    if bool(fluid_cfg.get("ground_enabled", True)):
        ground_mu = float(fluid_cfg.get("ground_mu", 0.05))
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=ground_mu))

    # Reuse the exact collider, table and seeded particle construction for
    # online coupling. Its owner replicates this template before finalizing.
    if live_hand is not None:
        if hand_motion is not live_hand or stirrer is None:
            raise ValueError("live_hand requires the stirred hand fixture")
        return live_hand.assemble(
            builder, source_particle_count, destination_particle_count,
            src_cup_body, dest_cup_body, stirrer_body,
            (glass_vertices, glass_faces, glass_normals, dst_visual_world, stirrer_mesh,
             table_vertices_world, table_faces),
        )

    # ---- finalise model ----
    model = builder.finalize()
    model.set_gravity(wp.vec3(0.0, 0.0, -9.81))
    logger.info("newton_mpm_pour: bodies={} joints={} coords={} particles={}",
                model.body_count, model.joint_count,
                model.joint_coord_count, n_particles)

    # ---- Rigid-body contact solver (dynamic cup mode only) ----
    # SolverXPBD handles robot-mesh → cup-mesh contact each substep.
    _xpbd_solver = None
    _rigid_contacts = None
    if is_dynamic:
        # -- Fix body masses after finalize --
        # Newton cannot compute mass from a hollow (is_solid=False) surface mesh.
        # We set the cup mass explicitly and zero out all robot body masses so
        # that XPBD treats the robot as a set of kinematic obstacles — contact
        # impulses land exclusively on the cup and the robot never trembles from
        # self-collision resolution.
        _cup_mass = float(src_c.get("mass_kg", 0.2))
        if _cup_mass <= 0.0:
            raise ValueError("cups.source.mass_kg must be positive")
        _r_avg = (cup_rt + cup_rb) / 2.0
        # Thin-walled cylinder inertia (body Z = cup axis):
        _Iz  = 0.5 * _cup_mass * _r_avg ** 2
        _Ixy = _cup_mass * (_r_avg ** 2 / 2.0 + cup_h ** 2 / 12.0)

        _mass_np        = model.body_mass.numpy().copy()
        _inv_mass_np    = model.body_inv_mass.numpy().copy()
        _inv_inertia_np = model.body_inv_inertia.numpy().copy()  # (n_bodies, 3, 3)

        # Cup: give it physical mass so gravity and XPBD contacts can move it.
        _mass_np[src_cup_body]        = _cup_mass
        _inv_mass_np[src_cup_body]    = 1.0 / _cup_mass
        _inv_inertia_np[src_cup_body] = np.diag(
            [1.0 / _Ixy, 1.0 / _Ixy, 1.0 / _Iz]
        ).astype(np.float32)

        # Robot bodies: zero mass → XPBD never corrects their velocity.
        # Their transforms are driven purely by eval_fk each frame.
        for _bidx in range(1, 1 + n_robot_bodies):
            _mass_np[_bidx]        = 0.0
            _inv_mass_np[_bidx]    = 0.0
            _inv_inertia_np[_bidx] = np.zeros((3, 3), dtype=np.float32)

        model.body_mass.assign(_mass_np)
        model.body_inv_mass.assign(_inv_mass_np)
        model.body_inv_inertia.assign(_inv_inertia_np)
        logger.info(
            "newton_mpm_pour: cup mass={:.3f} kg; {} robot bodies made kinematic for XPBD",
            _cup_mass, n_robot_bodies,
        )

        from newton.solvers import SolverXPBD
        _rigid_model = _rigid_model_view(model)
        _xpbd_solver = SolverXPBD(_rigid_model, iterations=16, enable_restitution=False)
        _rigid_collision_pipeline = newton.CollisionPipeline(_rigid_model, soft_contact_max=0)
        _rigid_contacts = _rigid_collision_pipeline.contacts()
        logger.info("newton_mpm_pour: dynamic cup — SolverXPBD + Contacts created")

    # ---- MPM material (water-like viscous fluid) ----
    model.mpm.young_modulus.fill_(young_modulus)
    model.mpm.poisson_ratio.fill_(poisson_ratio)
    model.mpm.tensile_yield_ratio.fill_(tensile_yield)
    model.mpm.yield_stress.fill_(yield_stress)
    model.mpm.viscosity.fill_(viscosity)
    model.mpm.friction.fill_(mpm_friction)
    model.mpm.hardening_rate.fill_(hardening_rate)
    model.mpm.softening_rate.fill_(softening_rate)

    # ---- states ----
    state_0 = model.state()
    state_1 = model.state()

    # Robot joint-space tracking.
    # The source cup occupies a free joint (7 coords: pos+quat) added first;
    # all MJCF robot joints follow at offset 7.
    _cup_jq_count   = 7   # free-joint DOF for the kinematic cup body
    _robot_jq_offset = _cup_jq_count
    # Extra exact-Sharpa contact bodies have their own free coordinates after
    # the MJCF articulation; the external robot command still owns only the
    # carrier's native 56 coordinates.
    _n_robot_coords = mjcf_robot_coord_count

    # Match wax_apple_cut's readable ready pose instead of leaving the FR3
    # arm coordinates at zero (joint 4/6 would even lie outside their limits).
    if robot_loaded and _n_robot_coords > 0:
        _default_arm_q = np.asarray(
            robot_cfg.get(
                "default_arm_q", (0.0, -0.48, 0.0, -2.55, 0.0, 2.75, 0.78)
            ),
            dtype=np.float32,
        )
        if _default_arm_q.shape != (7,):
            raise ValueError("robot.default_arm_q must contain seven positions")
        _robot_q0 = state_0.joint_q.numpy().copy()
        if _n_robot_coords < 35:
            raise ValueError(
                "lemon-pick dual-FR3 MJCF must expose at least 35 coordinates"
            )
        _robot_q0[_robot_jq_offset : _robot_jq_offset + 7] = _default_arm_q
        _robot_q0[_robot_jq_offset + 28 : _robot_jq_offset + 35] = _default_arm_q
        state_0.joint_q.assign(_robot_q0)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        wp.copy(state_1.joint_q, state_0.joint_q)
        wp.copy(state_1.joint_qd, state_0.joint_qd)
        wp.copy(state_1.body_q, state_0.body_q)
        wp.copy(state_1.body_qd, state_0.body_qd)

    # Optional internal keyframe motion for the robot (sampled in step()).
    # Priority at runtime: inputs["robot_joint_q"] > internal motion > keep pose.
    _robot_kf_motion = None
    _robot_motion_cfg = cfg.get("robot", {}).get("motion", {}) or {}
    _robot_motion_path = _robot_motion_cfg.get("path")
    if robot_loaded and _n_robot_coords > 0 and _robot_motion_path:
        _robot_kf_motion = _load_robot_keyframes(
            str(_find_path(_robot_motion_path)), _n_robot_coords
        )
        logger.info("newton_mpm_pour: loaded robot keyframe motion from {}", _robot_motion_path)

    # ---- IK solver (optional) — drives the robot to reach toward the cup ----
    # Priority in step(): inputs["robot_joint_q"] > keyframe > IK > keep pose.
    # The IK solver builds its own Newton model from the MJCF (robot-only) and
    # maintains a warm-start joint_q between frames for smooth tracking.
    _ik_cfg = (cfg.get("robot") or {}).get("ik") or {}
    _ik_solver = None
    _ik_target_offset = np.zeros(3, dtype=np.float32)
    if bool(_ik_cfg.get("enabled", False)) and robot_loaded and mjcf_path is not None:
        from litchisim.engine.robot.ik_solver import NewtonIKSolver
        _ik_ee_link  = str(_ik_cfg.get("ee_link", "L_hand_base_link"))
        _ik_backend  = str(_ik_cfg.get("backend", "lbfgs"))
        _ik_solver = NewtonIKSolver(
            mjcf_path=str(mjcf_path),
            ee_link=_ik_ee_link,
            view_up="z",
            n_iters=int(_ik_cfg.get("n_iters", 100)),
            backend=_ik_backend,
            history_len=int(_ik_cfg.get("history_len", 10)),
            h0_scale=float(_ik_cfg.get("h0_scale", 1.0)),
            position_weight=float(_ik_cfg.get("position_weight", 1.0)),
            rotation_weight=float(_ik_cfg.get("rotation_weight", 0.0)),
            joint_limit_weight=float(_ik_cfg.get("joint_limit_weight", 0.1)),
        )
        _ik_target_offset = np.array(
            _ik_cfg.get("target_offset_zup", [0.0, 0.0, 0.15]), dtype=np.float32
        )
        logger.info(
            "newton_mpm_pour: IK solver enabled; ee_link={} backend={} offset={}",
            _ik_ee_link, _ik_backend, _ik_target_offset,
        )

    # ---- CuRobo motion generator (optional) ----
    # Plans a smooth, collision-aware joint trajectory to the cup goal, then
    # replays it frame-by-frame.  Re-plans whenever the cup moves more than
    # ``replan_distance`` metres or the current trajectory is exhausted.
    #
    # Priority in step():  socket > keyframe > curobo-traj > IK > keep pose.
    _curobo_cfg = (cfg.get("robot") or {}).get("curobo") or {}
    _curobo_gen = None
    _curobo_state: dict = {"traj": None, "step": 0, "last_target": None}
    _curobo_target_thr = float(_curobo_cfg.get("replan_distance", 0.05))
    _curobo_target_offset = np.array(
        _curobo_cfg.get("target_offset_zup", [0.0, 0.0, 0.15]), dtype=np.float32
    )
    if bool(_curobo_cfg.get("enabled", False)) and robot_loaded and mjcf_path is not None:
        from .motion_gen import CuroboMotionGen
        _tcp_off_raw = _curobo_cfg.get("ee_tcp_offset", None)
        _tcp_off = tuple(float(v) for v in _tcp_off_raw) if _tcp_off_raw is not None else None
        # Register the source cup mesh as a CuRobo collision obstacle.
        # Vertices are in cup-local frame (base at origin, axis along +Z);
        # the pose is updated before each re-plan to track the cup's current
        # world-frame transform.
        _cup_obs_dict = {
            "name": "source_cup",
            "vertices": src_collision_vertices.tolist(),
            "faces": src_collision_faces.flatten().tolist(),
            "pose": [
                float(pos0_zup[0]), float(pos0_zup[1]), float(pos0_zup[2]),
                # CuRobo's mesh world schema is an external wxyz boundary.
                float(quat0_zup_xyzw[3]), float(quat0_zup_xyzw[0]),
                float(quat0_zup_xyzw[1]), float(quat0_zup_xyzw[2]),
            ],
        }
        _curobo_gen = CuroboMotionGen(
            robot_cfg_path=str(_find_path(_curobo_cfg["robot_cfg"])),
            ee_link=str(_curobo_cfg.get("ee_link", "L_hand_base_link")),
            ee_tcp_offset=_tcp_off,
            time_dilation_factor=float(_curobo_cfg.get("time_dilation_factor", 0.5)),
            interpolation_dt=float(_curobo_cfg.get("interpolation_dt", 0.02)),
            num_ik_seeds=int(_curobo_cfg.get("num_ik_seeds", 32)),
            num_trajopt_seeds=int(_curobo_cfg.get("num_trajopt_seeds", 4)),
            warmup=bool(_curobo_cfg.get("warmup", True)),
            obstacle_meshes=[_cup_obs_dict],
        )
        logger.info("newton_mpm_pour: CuRobo motion generator ready")

    # ---- CSV trajectory replay (optional) --------------------------------
    # Reads a trajectory CSV (timestamp, left arm ×7, right arm ×7,
    # left_hand ×20 [0-255], right_hand ×10 [0-255]) and assembles a full
    # 56-DOF Newton joint_q at each frame.
    #
    # Priority in step(): socket > csv-traj > keyframe > curobo > IK > keep.
    # The CSV source takes top priority so a recorded episode drives everything.
    _csv_traj_fn = None   # callable: t (float) -> np.ndarray (56,) or None
    _csv_traj_cfg = (cfg.get("robot") or {}).get("csv_trajectory") or {}
    if bool(_csv_traj_cfg.get("enabled", False)) and robot_loaded:
        _csv_path = _find_path(str(_csv_traj_cfg["path"]))
        from demos.franka_linker_playback.loaders import (
            safe_load_mjcf_metadata,
            build_fr3_arm_params,
            build_linker_hand_params,
            load_arm_positions,
            load_hand_positions,
            normalize_arm_units,
            process_hand_data,
        )
        _csv_mjcf_meta = safe_load_mjcf_metadata(mjcf_path) if mjcf_path else {}
        _csv_arm_params_l = build_fr3_arm_params("left",  _csv_mjcf_meta)
        _csv_arm_params_r = build_fr3_arm_params("right", _csv_mjcf_meta)
        _csv_hand_params_l = build_linker_hand_params("L", _csv_mjcf_meta)
        _csv_hand_params_r = build_linker_hand_params("R", _csv_mjcf_meta)
        _csv_sample_dt = float(_csv_traj_cfg.get("sample_dt", 1.0 / 30.0))
        _csv_speedup   = float(_csv_traj_cfg.get("speedup", 1.0))
        _csv_arm_units = str(_csv_traj_cfg.get("arm_units", "auto"))

        # Load arm positions
        _csv_t_la, _csv_q_la, _src_la = load_arm_positions(
            _csv_path, "left",  sample_dt=_csv_sample_dt)
        _csv_t_ra, _csv_q_ra, _src_ra = load_arm_positions(
            _csv_path, "right", sample_dt=_csv_sample_dt)
        _csv_q_la = normalize_arm_units(_csv_q_la, _csv_arm_units).astype(np.float32)
        _csv_q_ra = normalize_arm_units(_csv_q_ra, _csv_arm_units).astype(np.float32)

        # Load hand positions (0-255 signals → radians)
        _csv_t_lh, _csv_q_lh_raw, _src_lh = load_hand_positions(_csv_path, "left",  sample_dt=_csv_sample_dt)
        _csv_t_rh, _csv_q_rh_raw, _src_rh = load_hand_positions(_csv_path, "right", sample_dt=_csv_sample_dt)
        _csv_q_lh = process_hand_data(_csv_q_lh_raw, _csv_hand_params_l).astype(np.float32)
        _csv_q_rh = process_hand_data(_csv_q_rh_raw, _csv_hand_params_r).astype(np.float32)

        logger.info(
            "newton_mpm_pour: CSV traj loaded — left_arm {} ({:.2f}s, src={}), "
            "right_arm {} ({:.2f}s), left_hand {} (src={}), right_hand {} (src={})",
            _csv_q_la.shape, float(_csv_t_la[-1] - _csv_t_la[0]), _src_la,
            _csv_q_ra.shape, float(_csv_t_ra[-1] - _csv_t_ra[0]),
            _csv_q_lh.shape, _src_lh, _csv_q_rh.shape, _src_rh,
        )

        # Build per-segment interpolators
        def _interp(t_arr, q_arr, t):
            """Linear interpolation (clamped)."""
            t = float(t)
            if t <= t_arr[0]:
                return q_arr[0].copy()
            if t >= t_arr[-1]:
                return q_arr[-1].copy()
            i = int(np.searchsorted(t_arr, t, side="right") - 1)
            i = max(0, min(i, len(t_arr) - 2))
            frac = float((t - t_arr[i]) / (t_arr[i + 1] - t_arr[i]))
            return ((1.0 - frac) * q_arr[i] + frac * q_arr[i + 1]).astype(np.float32)

        # Newton 56-DOF layout: [left_arm(7), left_hand(21), right_arm(7), right_hand(21)]
        _N56_LA = slice(0,   7)
        _N56_LH = slice(7,  28)
        _N56_RA = slice(28, 35)
        _N56_RH = slice(35, 56)

        def _csv_traj_fn(t: float) -> np.ndarray:  # noqa: F811
            ts = t * _csv_speedup
            q56 = np.zeros(56, dtype=np.float32)
            q56[_N56_LA] = _interp(_csv_t_la, _csv_q_la, ts)
            q56[_N56_RA] = _interp(_csv_t_ra, _csv_q_ra, ts)
            q56[_N56_LH] = _interp(_csv_t_lh, _csv_q_lh, ts)
            q56[_N56_RH] = _interp(_csv_t_rh, _csv_q_rh, ts)
            return q56

    # ---- HDF5 trajectory replay (optional) --------------------------------
    # Reads joint_state/position (N×14) from a robotwin HDF5 file and drives
    # the 56-DOF Newton robot (arms only; hands held at zero).
    # Priority in step(): socket > csv-traj > hdf5-traj > keyframe > curobo > IK > keep.
    _hdf5_traj_fn = None
    _hdf5_traj_cfg = (cfg.get("robot") or {}).get("hdf5_trajectory") or {}
    if bool(_hdf5_traj_cfg.get("enabled", False)) and robot_loaded:
        from .hdf5_source import Hdf5Source
        _hdf5_src = Hdf5Source.from_config(_hdf5_traj_cfg)
        _hdf5_speedup = float(_hdf5_traj_cfg.get("speedup", 1.0))

        def _hdf5_traj_fn(t: float) -> np.ndarray:
            return _hdf5_src.sample(t * _hdf5_speedup)["joint_q"]


    # before body_q).  Stored as body-frame so snapshot() can re-transform from
    # the current body_q each frame to animate the robot.
    # Tuple layout: (name, body_idx, verts_body, faces, norms_body, color)
    # Each MJCF body has 2 identical shapes (visual + collision); we take only the first.
    # Newton body_q / shape_transform are stored as [px, py, pz, qx, qy, qz, qw] (xyzw quat).
    robot_body_meshes: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray | None, tuple]] = []
    if robot_loaded and n_robot_bodies > 0 and robot_kinematics is None:
        _sx_np  = model.shape_transform.numpy()   # (n_shapes, 7)
        _col_np = model.shape_color.numpy()        # (n_shapes, 3)
        for _bidx in range(1, 1 + n_robot_bodies):
            _shapes = model.body_shapes.get(_bidx, [])
            if not _shapes:
                continue
            _sid = _shapes[0]   # skip identical collision duplicate
            _src = model.shape_source[_sid]
            if _src is None or not hasattr(_src, 'vertices'):
                continue
            _verts_local = np.asarray(_src.vertices, dtype=np.float32)
            _faces       = np.asarray(_src.indices,  dtype=np.int32).reshape(-1, 3)
            # Shape-local and body poses already use Newton-native xyzw.
            _sx     = _sx_np[_sid]
            _s_xyzw = np.asarray(_sx[3:7], dtype=np.float32)
            _R_local = _quat_to_mat3(_s_xyzw)
            _verts_body = _apply_xform(_verts_local, _sx[:3], _s_xyzw)
            # Body-frame normals: only rotate by shape-local R (body world R applied at render time).
            _norms_body: np.ndarray | None = None
            if _src.normals is not None and len(_src.normals) > 0:
                _nrm_local = np.asarray(_src.normals, dtype=np.float32)
                _norms_body = (_nrm_local @ _R_local.T).astype(np.float32)
            # Per-shape color from MJCF material
            _shape_color = tuple(float(c) for c in _col_np[_sid])
            robot_body_meshes.append(
                (f"robot_body_{_bidx}", _bidx, _verts_body, _faces, _norms_body, _shape_color)
            )

    # Snapshot of body_q right after default-pose FK — used in register() to
    # compute the initial world-space mesh positions.
    _robot_bq_init = state_0.body_q.numpy().copy()

    # ---- MPM solver ----
    mpm_cfg = SolverImplicitMPM.Config()
    mpm_cfg.voxel_size          = voxel_size
    mpm_cfg.grid_type           = grid_type
    mpm_cfg.max_iterations      = max_iterations
    mpm_cfg.tolerance           = tolerance
    mpm_cfg.transfer_scheme     = transfer_scheme
    mpm_cfg.integration_scheme  = integration_scheme
    mpm_cfg.velocity_basis      = velocity_basis
    mpm_cfg.strain_basis        = strain_basis
    mpm_cfg.warmstart_mode      = warmstart_mode
    mpm_cfg.critical_fraction   = critical_fraction
    mpm_cfg.collider_basis      = collider_basis
    # Dynamic bodies use their integrated body_qd; directly prescribed legacy
    # bodies use consecutive transforms.  This is resolved from "auto" above.
    mpm_cfg.collider_velocity_mode = collider_velocity_mode
    mpm_solver = make_mpm_solver(
        model, mpm_cfg, native_dt=sub_dt, volume_recovery_fraction=fluid_cfg.get("volume_recovery_fraction", 0.0),
        volume_recovery_measurement=fluid_cfg.get("volume_recovery_measurement", "grid"),
        critical_packing_fraction=fluid_cfg.get("critical_packing_fraction", 0.0),
        point_storage=fluid_cfg.get("pic_storage_per_cell"),
    )
    logger.info(
        "newton_mpm_pour: MPM collider boundary — basis={}, mode={}, friction={:.3f}",
        collider_basis,
        collider_velocity_mode,
        collider_friction,
    )

    # All bodies are kinematic for MPM (mass overridden to zero).
    mpm_solver.setup_collider(
        body_mass=wp.zeros_like(model.body_mass),
        body_q=state_0.body_q,
    )
    _collider_body_index_device = mpm_solver.collider_body_index
    _coupling_reducer = BatchedImpulseReducer(
        (int(src_cup_body), int(dest_cup_body)), device=model.device
    )
    def _empty_coupling():
        return {
            "linear_impulse_world_ns": np.zeros(3, dtype=np.float64),
            "angular_impulse_about_world_origin_nms": np.zeros(3, dtype=np.float64),
            "impulse_sample_count": 0,
        }

    _last_coupling = {
        "source": _empty_coupling(),
        "destination": _empty_coupling(),
    }
    # External-coupling scenes already receive the rigid pose from MuJoCo.
    # Keep the previous target as a small host-side command buffer instead of
    # reading the full Newton body_q array at every control step.
    _initial_external_source_pose = state_0.body_q.numpy()[src_cup_body].copy()
    _initial_external_destination_pose = (
        state_0.body_q.numpy()[dest_cup_body].copy()
        if external_destination_pose else None
    )
    _external_source_pose = _initial_external_source_pose.copy()
    _external_destination_pose = (
        None if _initial_external_destination_pose is None
        else _initial_external_destination_pose.copy()
    )

    # ---- Differentiable particle thermal sensor ----
    # Temperature is a Lagrangian scalar: it follows persistent water-particle
    # IDs automatically, while the sensor evaluates local heat diffusion after
    # each MPM substep using the particles' updated positions.
    _thermal_cfg = ((cfg.get("sensors") or {}).get("thermal") or {})
    _thermal_enabled = bool(_thermal_cfg.get("enabled", False))
    thermal_sensor = None
    _thermal_integration_substeps = 1
    _thermal_initial_std = 0.0
    _thermal_color_min = float(_thermal_cfg.get("color_min_c", 20.0))
    _thermal_color_max = float(_thermal_cfg.get("color_max_c", 80.0))
    if _thermal_enabled and n_particles > 0:
        _thermal_integration_substeps = _thermal_cfg.get("integration_substeps", 1)
        if type(_thermal_integration_substeps) is not int or _thermal_integration_substeps <= 0:
            raise ValueError("sensors.thermal.integration_substeps must be a positive integer")
        _cold_c = float(
            _thermal_cfg.get(
                "cold_temperature_c",
                _thermal_cfg.get("initial_temperature_c", 20.0),
            )
        )
        _hot_c = float(_thermal_cfg.get("hot_temperature_c", 80.0))
        _hot_fraction = float(_thermal_cfg.get("hot_lower_fraction", 0.50))
        _initial_z = model.particle_q.numpy()[:n_particles, 2]
        _initial_temperature = _stratified_temperature(
            _initial_z,
            cold_temperature=_cold_c,
            hot_temperature=_hot_c,
            hot_lower_fraction=_hot_fraction,
        )
        for field, particle_slice in (
            ("source_temperature_c", slice(0, source_particle_count)),
            ("destination_temperature_c", slice(source_particle_count, n_particles)),
        ):
            if field in _thermal_cfg:
                value = float(_thermal_cfg[field])
                if not math.isfinite(value):
                    raise ValueError(f"sensors.thermal.{field} must be finite")
                _initial_temperature[particle_slice] = value
        _thermal_initial_std = float(_initial_temperature.std())

        thermal_sensor = ParticleThermalSolver(
            n_particles,
            device=model.device,
            initial_temperature=_initial_temperature,
            smoothing_length=float(
                _thermal_cfg.get("smoothing_length", 2.0 * grid_spacing)
            ),
            diffusivity=float(_thermal_cfg.get("diffusivity_m2_s", 5.0e-5)),
            ambient_temperature=float(
                _thermal_cfg.get("ambient_temperature_c", 20.0)
            ),
            cooling_rate=float(_thermal_cfg.get("cooling_rate_per_s", 0.0)),
            max_neighbors=int(_thermal_cfg.get("max_neighbors", 128)),
            # This forward-only scene needs no differentiable neighbor snapshots.
            stream_worlds=1 if (is_dynamic and motion is None) or _thermal_cfg.get("forward_only_stream", False) else None,
        )
        logger.info(
            "newton_mpm_pour: thermal sensor enabled — T=[{:.1f}, {:.1f}] C, "
            "alpha={:.3e} m^2/s, h={:.4f} m, scalar_substeps={}",
            float(_initial_temperature.min()),
            float(_initial_temperature.max()),
            float(_thermal_cfg.get("diffusivity_m2_s", 5.0e-5)),
            thermal_sensor.smoothing_length,
            _thermal_integration_substeps,
        )

    # One reusable Warp buffer writes externally owned rigid poses into MPM.
    _cup_xform_buf = wp.zeros(1, dtype=wp.transform)
    _drive_cfg = src_c.get("motion_drive", {}) or {}
    _drive_enabled = is_dynamic and bool(_drive_cfg.get("enabled", False))

    def _pose_sample(t, sample=None):
        target = pour_motion.sample(t) if sample is None else sample(t)
        pos, quat = _yup_pose_to_zup(*target)
        return pos + _pour_offset, quat

    def _drive_sample(t):
        pos, quat = _pose_sample(t)
        next_pos, next_quat = _pose_sample(t + sub_dt)
        return (np.concatenate((pos, quat)), (next_pos - pos) / sub_dt,
                _angular_velocity_xyzw(quat, next_quat, sub_dt))

    # The files prescribe targets, not body poses in the dynamic solve. Keep
    # the original frame/substep timing, including the last velocity sample.
    _script = None
    _frames = math.ceil(duration / frame_dt)
    # Only deterministic, side-effect-free kinematic samplers opt into the
    # table. Feedback controllers still receive every substep at run time.
    prescribed = getattr(motion, "prescribed_sample", None)
    record_cup = not is_dynamic and not external_cup_pose and (motion is None or prescribed is not None)
    if (motion is None and _drive_enabled) or record_cup:
        times = (k * frame_dt + j * sub_dt for k in range(_frames) for j in range(substeps))
        if _drive_enabled:
            samples = zip(*(_drive_sample(t) for t in times))
            _script = tuple(wp.array(np.asarray(values, dtype=np.float32), dtype=dtype, device=model.device)
                            for values, dtype in zip(samples, (wp.transform, wp.vec3, wp.vec3)))
        else:
            # Contact capture records the post-integration pose for each time.
            # Supply the endpoint of each substep as in the external cup path.
            if hand_motion is not None:
                times = (t + sub_dt for t in times)
            poses = np.array([np.concatenate(_pose_sample(t, prescribed)) for t in times], dtype=np.float32)
            _script = (wp.array(poses, dtype=wp.transform, device=model.device),)
    if stirrer is not None:
        paddle_poses = [stir_motion((i + 1) * sub_dt, dst_pos_zup, **stirrer)
                        for i in range(_frames * substeps)]
        paddle_poses = wp.array(np.asarray(paddle_poses, np.float32),
                                dtype=wp.transform, device=model.device)
    _live_target = tuple(wp.empty(1, dtype=dtype, device=model.device)
                         for dtype in (wp.transform, wp.vec3, wp.vec3))
    _drive_position_stiffness = float(_drive_cfg.get("position_stiffness", 80.0))
    _drive_position_damping = float(_drive_cfg.get("position_damping", 8.0))
    _drive_rotation_stiffness = float(_drive_cfg.get("rotation_stiffness", 0.8))
    _drive_rotation_damping = float(_drive_cfg.get("rotation_damping", 0.08))
    _drive_gravity_force = (
        float(src_c.get("mass_kg", 0.2)) * 9.81
        if bool(_drive_cfg.get("compensate_gravity", True))
        else 0.0
    )
    if _drive_enabled:
        logger.info(
            "newton_mpm_pour: compliant source-cup motion drive enabled — "
            "Kp=({:.1f} N/m, {:.2f} Nm/rad)",
            _drive_position_stiffness,
            _drive_rotation_stiffness,
        )

    _initial_state = model.state()
    _initial_state.assign(state_0)
    _initial_temperature_copy = (
        None if thermal_sensor is None else thermal_sensor.temperature.numpy().copy()
    )

    every = int(cfg.get("render", {}).get("every", 1))

    # ------------------------------------------------------------------
    # Closures
    # ------------------------------------------------------------------

    def register(fe):
        if hand_motion is not None:
            hand_motion.register(fe)
        fe.add_particles("liquid", count=n_particles,
                         radius=float(p_cfg.get("display_radius", p_radius * 0.85)),
                         color=tuple(p_cfg.get("color", [0.04, 0.34, 0.95, 1.0])))
        if thermal_sensor is not None:
            fe.add_scalar("sensors/thermal/mean_temperature_c")
            fe.add_scalar("sensors/thermal/min_temperature_c")
            fe.add_scalar("sensors/thermal/max_temperature_c")
            fe.add_scalar("sensors/thermal/std_temperature_c")
            fe.add_scalar("sensors/thermal/mixing_index")
        # The two vessels share the same downloaded glass model and material.
        # Externally driven vessel vertices remain local so update_pose can
        # animate them; stationary destination vertices are world transformed.
        fe.add_mesh(
            "source_cup",
            glass_vertices,
            glass_faces,
            color=glass_color,
            solid=True,
            normals=glass_normals,
        )
        fe.add_mesh(
            "dest_cup",
            glass_vertices if external_destination_pose else dst_visual_world,
            glass_faces,
            color=glass_color,
            solid=True,
            normals=glass_normals,
        )
        if external_destination_pose:
            fe.update_pose("dest_cup", dst_pos_zup, dst_quat_xyzw)
        if stirrer is not None:
            fe.add_mesh("stirrer", np.asarray(stirrer_mesh.vertices, np.float32),
                        np.asarray(stirrer_mesh.faces, np.int32),
                        color=(.38, .40, .43, 1.), solid=True)
        if second is not None:
            fe.add_mesh("second_cup", glass_vertices + second, glass_faces,
                        color=glass_color, solid=True, normals=glass_normals)
        if table_vertices_world is not None and table_faces is not None:
            fe.add_mesh(
                "work_table",
                table_vertices_world,
                table_faces,
                color=tuple(table_cfg.get("color", (0.18, 0.20, 0.23))),
                solid=True,
            )
        # Robot bodies: one solid mesh per body.
        # Compute initial world-space positions from the default-pose body_q.
        for _mesh_name, _bidx, _verts_body, _faces, _norms_body, _color in robot_body_meshes:
            _bq     = _robot_bq_init[_bidx]
            _b_xyzw = np.asarray(_bq[3:7], dtype=np.float32)
            _R_b    = _quat_to_mat3(_b_xyzw)
            _init_v = _apply_xform(_verts_body, _bq[:3], _b_xyzw)
            _init_n = (_norms_body @ _R_b.T).astype(np.float32) if _norms_body is not None else None
            fe.add_mesh(_mesh_name, _init_v, _faces,
                        color=_color, solid=True, normals=_init_n)
        if robot_kinematics is not None:
            for _part in robot_kinematics.all_visual_parts:
                fe.add_mesh(
                    _part.name,
                    _part.vertices,
                    _part.faces,
                    color=(1.0, 1.0, 1.0),
                    solid=True,
                    vertex_colors=_part.vertex_colors,
                )
                _position, _quaternion = robot_kinematics.visual_pose(_part)
                fe.update_pose(_part.name, _position, _quaternion)

    def _apply_body_pose(state, body, pos_zup, q_xyzw):
        """Write one externally owned cup transform into state.body_q."""
        qx, qy, qz, qw = (float(value) for value in q_xyzw)
        _cup_xform_buf.fill_(wp.transform(
            wp.vec3(float(pos_zup[0]), float(pos_zup[1]), float(pos_zup[2])),
            wp.quat(qx, qy, qz, qw),
        ))
        wp.copy(state.body_q, _cup_xform_buf, dest_offset=body, count=1)

    def _external_pose(inputs, key):
        value = inputs.get(key) if inputs else None
        if value is None:
            return None
        value = np.asarray(value, dtype=np.float32)
        if value.shape != (7,) or not np.isfinite(value).all():
            raise ValueError(
                f"{key} must be finite [position, quaternion_xyzw]"
            )
        norm = float(np.linalg.norm(value[3:]))
        if norm <= 1.0e-12:
            raise ValueError(f"{key} quaternion must be nonzero")
        value = value.copy()
        value[3:] /= norm
        return value

    def _sync_sharpa_contact_poses(state) -> None:
        if robot_kinematics is None or not sharpa_contact_bindings:
            return
        collision_poses = robot_kinematics.hand_collision_poses()
        tactile_poses = robot_kinematics.tactile_poses()
        body_q = state.body_q.numpy()
        body_qd = state.body_qd.numpy()
        for body_id, kind, key in sharpa_contact_bindings:
            position, quaternion = (
                collision_poses[key] if kind == "collision" else tactile_poses[key]
            )
            body_q[body_id, :3] = position
            body_q[body_id, 3:] = np.asarray(quaternion, dtype=np.float32)
            body_qd[body_id] = 0.0
        state.body_q.assign(body_q)
        state.body_qd.assign(body_qd)

    def step(t, inputs):
        nonlocal state_0, state_1, _external_source_pose, _external_destination_pose
        # Determine robot joint_q for this frame.
        # Priority: socket > CSV trajectory > keyframe > curobo trajectory > IK > keep current.
        _new_jq = (inputs.get("robot_joint_q") if inputs else None)
        _drive_active = _drive_enabled and bool(
            inputs.get("source_cup_drive_enabled", True) if inputs else True
        )
        _external_target_pose = _external_pose(inputs, "source_cup_pose")
        _external_destination_target_pose = _external_pose(
            inputs, "destination_cup_pose"
        )
        if external_cup_pose and _external_target_pose is None:
            raise ValueError("external source cup mode requires source_cup_pose every frame")
        if external_destination_pose and _external_destination_target_pose is None:
            raise ValueError(
                "external destination cup mode requires destination_cup_pose every frame"
            )
        _external_start_pose = None
        if not is_dynamic and _external_target_pose is not None:
            _external_start_pose = (
                _external_source_pose.copy() if external_cup_pose
                else state_0.body_q.numpy()[src_cup_body].copy()
            )
        frame = round(t / frame_dt)
        recorded = (_script is not None and 0 <= frame < _frames
                    and abs(frame * frame_dt - t) < 1.e-10)
        _external_destination_start_pose = (
            _external_destination_pose.copy()
            if external_destination_pose else None
        )
        _coupling_reducer.reset()
        for _coupling in _last_coupling.values():
            _coupling["linear_impulse_world_ns"].fill(0.0)
            _coupling["angular_impulse_about_world_origin_nms"].fill(0.0)
            _coupling["impulse_sample_count"] = 0
        _sharpa_pose_changed = False
        _new_hand_q = inputs.get("robot_hand_q") if inputs else None
        if _new_hand_q is not None:
            if robot_kinematics is None:
                raise ValueError("robot_hand_q requires the exact lemon Sharpa model")
            _hand_command = np.asarray(_new_hand_q, dtype=np.float64).reshape(-1)
            if _hand_command.size != robot_kinematics.hand.nq:
                raise ValueError(
                    f"robot_hand_q must contain {robot_kinematics.hand.nq} Sharpa "
                    f"coordinates, got {_hand_command.size}"
                )
            robot_kinematics.set_hand_q(_hand_command)
            _sharpa_pose_changed = True

        # ---- CSV trajectory replay (highest non-socket priority) ----
        if _new_jq is None and _csv_traj_fn is not None:
            _new_jq = _csv_traj_fn(t)

        # ---- HDF5 trajectory replay ----
        if _new_jq is None and _hdf5_traj_fn is not None:
            _new_jq = _hdf5_traj_fn(t)

        if _new_jq is None and _robot_kf_motion is not None:
            _new_jq = _robot_kf_motion(t)

        # ---- CuRobo: play back planned trajectory; re-plan when target moves ----
        if _new_jq is None and _curobo_gen is not None:
            # Cup pose (base position + orientation) in Z-up world frame.
            if is_dynamic:
                _bq_now = state_0.body_q.numpy()[src_cup_body]
                _cup_ctr_c = np.array(_bq_now[:3], dtype=np.float32)
                _cup_q_xyzw_c = np.asarray(_bq_now[3:7], dtype=np.float32)
            else:
                _pos_yup_c, _quat_yup_c = pour_motion.sample(t)
                _cup_ctr_c, _cup_q_xyzw_c = _yup_pose_to_zup(_pos_yup_c, _quat_yup_c)
                _cup_ctr_c = _cup_ctr_c + _pour_offset
            _c_target = _cup_ctr_c + _curobo_target_offset

            _cst = _curobo_state
            _need_plan = (
                _cst["traj"] is None
                or _cst["last_target"] is None
                or np.linalg.norm(_c_target - _cst["last_target"]) > _curobo_target_thr
                or _cst["step"] >= len(_cst["traj"])
            )
            if _need_plan:
                # Sync cup obstacle in curobo world model before planning so
                # the planner accounts for the cup's current position and
                # orientation when computing collision-free trajectories.
                _curobo_gen.update_obstacle_pose(
                    "source_cup", _cup_ctr_c, _cup_q_xyzw_c
                )
                _q56_cur = state_0.joint_q.numpy()[
                    _robot_jq_offset : _robot_jq_offset + _n_robot_coords
                ]
                _q14_cur = _curobo_gen.q56_to_q14(_q56_cur)
                _traj14 = _curobo_gen.plan_to_pose(_q14_cur, _c_target)
                if _traj14 is not None:
                    _cst["traj"] = np.array(
                        [_curobo_gen.q14_to_q56(r, _q56_cur) for r in _traj14],
                        dtype=np.float32,
                    )
                    _cst["step"] = 0
                    _cst["last_target"] = _c_target.copy()
                else:
                    _cst["traj"] = None  # planning failed; fall through to IK

            if _cst["traj"] is not None and _cst["step"] < len(_cst["traj"]):
                _new_jq = _cst["traj"][_cst["step"]]
                _cst["step"] += 1

        if _new_jq is None and _ik_solver is not None:
            # Compute the current cup centre in Z-up world frame.
            if is_dynamic:
                _bq_now = state_0.body_q.numpy()[src_cup_body]
                _cup_ctr = np.array(_bq_now[:3], dtype=np.float32)
            else:
                _pos_yup, _ = pour_motion.sample(t)
                _cup_ctr = np.array(
                    [_pos_yup[0], -_pos_yup[2], _pos_yup[1]], dtype=np.float32
                ) + _pour_offset
            _new_jq = _ik_solver.solve(_cup_ctr + _ik_target_offset)
        if _new_jq is not None and robot_loaded and _n_robot_coords > 0:
            _command = np.asarray(_new_jq, dtype=np.float32).reshape(-1)
            if _command.size == 14:
                # Convenient manipulation interface: [left arm 7, right arm 7].
                _expanded = state_0.joint_q.numpy()[
                    _robot_jq_offset : _robot_jq_offset + _n_robot_coords
                ].copy()
                _expanded[:7] = _command[:7]
                _expanded[28:35] = _command[7:]
                _command = _expanded
            if _command.size != _n_robot_coords:
                raise ValueError(
                    "robot_joint_q must contain either 14 arm coordinates or "
                    f"all {_n_robot_coords} robot coordinates, got {_command.size}"
                )

            # In dynamic mode: eval_fk reads joint_qd[0:6]=0 for the cup free-joint
            # and overwrites body_qd[cup]=0, erasing any velocity XPBD gave the cup.
            # Save and restore the cup state to work around this.
            _preserved_body_states = {}
            _bq_tmp = state_0.body_q.numpy()
            _bqd_tmp = state_0.body_qd.numpy()
            if is_dynamic or external_cup_pose:
                _preserved_body_states[src_cup_body] = (
                    _bq_tmp[src_cup_body].copy(),
                    _bqd_tmp[src_cup_body].copy(),
                )
            if external_destination_pose:
                _preserved_body_states[dest_cup_body] = (
                    _bq_tmp[dest_cup_body].copy(),
                    _bqd_tmp[dest_cup_body].copy(),
                )

            # Write new robot joint angles and run FK.
            _jq_full = state_0.joint_q.numpy().copy()
            _jq_full[_robot_jq_offset:_robot_jq_offset + _n_robot_coords] = \
                _command
            state_0.joint_q.assign(_jq_full)
            newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

            if robot_kinematics is not None:
                robot_kinematics.set_arm_q(_command[:7], _command[28:35])
                robot_kinematics.sync_hands_to_arms()
                _sharpa_pose_changed = True

            # Restore externally owned or dynamic cup state that FK may reset.
            if _preserved_body_states:
                _bq_full  = state_0.body_q.numpy().copy()
                _bqd_full = state_0.body_qd.numpy().copy()
                for _body, (_pose, _velocity) in _preserved_body_states.items():
                    _bq_full[_body] = _pose
                    _bqd_full[_body] = _velocity
                state_0.body_q.assign(_bq_full)
                state_0.body_qd.assign(_bqd_full)

        if _sharpa_pose_changed:
            _sync_sharpa_contact_poses(state_0)

        # Per-substep integration.
        for i in range(substeps):
            if not is_dynamic:
                if _external_target_pose is not None:
                    # MuJoCo owns the rigid cup.  Move the MPM boundary through
                    # the measured interval instead of teleporting to its end.
                    _fraction = float(i + 1) / float(substeps)
                    _position = (
                        (1.0 - _fraction) * _external_start_pose[:3]
                        + _fraction * _external_target_pose[:3]
                    )
                    _quaternion = _quat_nlerp_shortest(
                        _external_start_pose[3:], _external_target_pose[3:], _fraction
                    )
                    _apply_body_pose(
                        state_0, src_cup_body, _position, _quaternion
                    )
                elif recorded:
                    wp.copy(state_0.body_q, _script[0], dest_offset=src_cup_body,
                            src_offset=frame * substeps + i, count=1)
                else:
                    _apply_body_pose(state_0, src_cup_body, *_pose_sample(t + i * sub_dt))

            if stirrer is not None:
                if not recorded:
                    raise ValueError("the stirrer requires an on-grid cradle trajectory")
                wp.copy(state_0.body_q, paddle_poses, dest_offset=stirrer_body,
                        src_offset=frame * substeps + i, count=1)
            if external_destination_pose:
                _fraction = float(i + 1) / float(substeps)
                _position = (
                    (1.0 - _fraction) * _external_destination_start_pose[:3]
                    + _fraction * _external_destination_target_pose[:3]
                )
                _quaternion = _quat_nlerp_shortest(
                    _external_destination_start_pose[3:],
                    _external_destination_target_pose[3:],
                    _fraction,
                )
                _apply_body_pose(
                    state_0, dest_cup_body, _position, _quaternion
                )

            # MPM advances into a distinct state, matching Newton's upstream
            # liquid examples and preserving the P1d/GIMP history fields.
            # Rigid and joint poses are prescribed inputs, so mirror them into
            # the output state before the particle solve and state swap.
            wp.copy(state_1.body_q, state_0.body_q)
            wp.copy(state_1.body_qd, state_0.body_qd)
            if model.joint_coord_count > 0:
                wp.copy(state_1.joint_q, state_0.joint_q)
                wp.copy(state_1.joint_qd, state_0.joint_qd)

            state_0.clear_forces()

            if _drive_active:
                # A wrench drive preserves the actual dynamic body: gravity,
                # table/hand contacts, and external perturbations all remain
                # in the XPBD solve. Unlike direct body_q writes this is not a
                # kinematic teleport and can be disabled when robot control
                # takes ownership of the glass.
                if recorded:
                    targets = _script
                    sample = frame * substeps + i
                else:
                    # User-supplied live motion and off-grid calls retain exact sampling.
                    pose, linear, angular = _drive_sample(t + i * sub_dt)
                    targets = _live_target
                    targets[0].fill_(wp.transform(wp.vec3(*pose[:3]), wp.quat(*pose[3:])))
                    targets[1].fill_(wp.vec3(*linear))
                    targets[2].fill_(wp.vec3(*angular))
                    sample = 0
                wp.launch(
                    _apply_body_pose_drive,
                    dim=1,
                    inputs=(
                        state_0.body_q,
                        state_0.body_qd,
                        state_0.body_f,
                        *targets,
                        sample,
                        src_cup_body,
                        _drive_position_stiffness,
                        _drive_position_damping,
                        _drive_rotation_stiffness,
                        _drive_rotation_damping,
                        _drive_gravity_force,
                    ),
                    device=model.device,
                )

            if is_dynamic:
                # Dynamic cup: detect robot-cup rigid contacts and resolve with XPBD.
                # XPBD writes to state_1; we copy body_q/body_qd back to state_0 so
                # that MPM (always in-place on state_0) sees the updated cup position.
                # Avoids state-swap which would break MPM's internal body_q reference.
                _rigid_collision_pipeline.collide(state_0, _rigid_contacts)
                _xpbd_solver.step(state_0, state_1, None, _rigid_contacts, sub_dt)
                wp.copy(state_0.body_q,  state_1.body_q)
                wp.copy(state_0.body_qd, state_1.body_qd)

            # MPM particle update — reads the current moving-cup body_q.
            mpm_solver.step(state_0, state_1, None, None, sub_dt)
            _impulse, _position, _collider_id = mpm_solver.collect_collider_impulses(state_1)
            # Keep the reduction on the simulation device.  The previous path
            # copied three full contact arrays to NumPy at every substep,
            # forcing a global CUDA synchronization before the next MPM solve.
            _coupling_reducer.add(
                _impulse, _position, _collider_id, _collider_body_index_device
            )
            if project_outside:
                # Newton's upstream MPM examples pass the real step size here;
                # it is required to evaluate moving-collider end poses and
                # contact velocities consistently.
                mpm_solver.project_outside(state_1, state_1, sub_dt)
            state_0, state_1 = state_1, state_0
            if thermal_sensor is not None:
                thermal_sensor.step(
                    state_0.particle_q,
                    sub_dt,
                    substeps=_thermal_integration_substeps,
                )
        if external_cup_pose:
            _external_source_pose = _external_target_pose.copy()
        if external_destination_pose:
            _external_destination_pose = _external_destination_target_pose.copy()

    def snapshot(fe, t):
        if hand_motion is not None:
            hand_motion.snapshot(fe, t)
        # Liquid particles.
        _particle_positions = state_0.particle_q.numpy()
        if thermal_sensor is None:
            fe.update_particles("liquid", _particle_positions)
        else:
            _temperature = thermal_sensor.temperature.numpy()
            fe.update_particles(
                "liquid",
                _particle_positions,
                colors=_temperature_to_rgb(
                    _temperature, _thermal_color_min, _thermal_color_max
                ),
            )
            fe.update_scalar(
                "sensors/thermal/mean_temperature_c",
                float(_temperature.mean()),
            )
            fe.update_scalar(
                "sensors/thermal/min_temperature_c",
                float(_temperature.min()),
            )
            fe.update_scalar(
                "sensors/thermal/max_temperature_c",
                float(_temperature.max()),
            )
            _temperature_std = float(_temperature.std())
            _mixing_index = (
                1.0
                if _thermal_initial_std <= 1.0e-8
                else float(
                    np.clip(
                        1.0 - _temperature_std / _thermal_initial_std,
                        0.0,
                        1.0,
                    )
                )
            )
            fe.update_scalar(
                "sensors/thermal/std_temperature_c",
                _temperature_std,
            )
            fe.update_scalar(
                "sensors/thermal/mixing_index",
                _mixing_index,
            )

        # Source cup pose.
        if is_dynamic or external_cup_pose:
            # Dynamic cup: read actual rigid-body transform from simulation state.
            # body_q[i] = [px, py, pz, qx, qy, qz, qw]  (Newton xyzw convention)
            _bq = state_0.body_q.numpy()
            _cup_bq = _bq[src_cup_body]
            _cup_pos    = _cup_bq[:3].astype(np.float32)
            _cup_q_xyzw = np.asarray(_cup_bq[3:7], dtype=np.float32)
            fe.update_pose("source_cup", _cup_pos, _cup_q_xyzw)
        else:
            # Kinematic cup: follow motion YAML (unmodified).
            pos_yup, quat_yup = pour_motion.sample(t)
            pos_zup, q_xyzw   = _yup_pose_to_zup(pos_yup, quat_yup)
            fe.update_pose("source_cup", pos_zup + _pour_offset, q_xyzw)
        if stirrer is not None:
            stir_pose = state_0.body_q.numpy()[stirrer_body]
            fe.update_pose("stirrer", stir_pose[:3], stir_pose[3:])
        if external_destination_pose:
            _dest_pose = state_0.body_q.numpy()[dest_cup_body]
            fe.update_pose("dest_cup", _dest_pose[:3], _dest_pose[3:])

        # Robot body meshes — re-transform from current body_q so FK-driven
        # motion is reflected in the visualisation.
        if robot_loaded and robot_body_meshes:
            _bq_cur = state_0.body_q.numpy()
            for _mesh_name, _bidx, _verts_body, _faces, _norms_body, _color in robot_body_meshes:
                _bq     = _bq_cur[_bidx]
                _b_xyzw = np.asarray(_bq[3:7], dtype=np.float32)
                _R_b    = _quat_to_mat3(_b_xyzw)
                _cur_v  = _apply_xform(_verts_body, _bq[:3], _b_xyzw)
                _cur_n  = (_norms_body @ _R_b.T).astype(np.float32) if _norms_body is not None else None
                fe.update_mesh(_mesh_name, _cur_v, normals=_cur_n)
        if robot_kinematics is not None:
            for _part in robot_kinematics.all_visual_parts:
                _position, _quaternion = robot_kinematics.visual_pose(_part)
                fe.update_pose(_part.name, _position, _quaternion)

    point_checks = getattr(mpm_solver, "point_checks", None)

    def verify() -> None:
        if point_checks is not None:
            peak = point_checks.validate()
            logger.info("newton_mpm_pour: peak PIC occupancy {} / {}", peak, point_checks.capacity)
        if thermal_sensor is not None:
            thermal_sensor.validate()
        positions = state_0.particle_q.numpy()[:n_particles]
        if not np.isfinite(positions).all():
            raise RuntimeError("newton_mpm_pour produced non-finite particle positions")
        if is_dynamic:
            cup_pose = state_0.body_q.numpy()[src_cup_body]
            cup_velocity = state_0.body_qd.numpy()[src_cup_body]
            if not np.isfinite(cup_pose).all() or not np.isfinite(cup_velocity).all():
                raise RuntimeError("newton_mpm_pour produced a non-finite dynamic cup")
            if float(model.body_mass.numpy()[src_cup_body]) <= 0.0:
                raise RuntimeError("newton_mpm_pour source cup is not force-responsive")
            if thermal_sensor is not None:
                temperature = thermal_sensor.temperature.numpy()
                if not np.isfinite(temperature).all():
                    raise RuntimeError("newton_mpm_pour produced non-finite temperature")
                logger.info(
                    "newton_mpm_pour: dynamic scene final T=[{:.1f}, {:.1f}] C, "
                    "std={:.2f} C",
                    float(temperature.min()),
                    float(temperature.max()),
                    float(temperature.std()),
                )
            logger.info(
                "newton_mpm_pour: dynamic source cup is finite with mass {:.3f} kg",
                float(model.body_mass.numpy()[src_cup_body]),
            )
            if _drive_enabled:
                target_pos_yup, target_quat_yup = pour_motion.sample(duration)
                target_pos, target_q_xyzw = _yup_pose_to_zup(
                    target_pos_yup, target_quat_yup
                )
                target_pos = np.asarray(target_pos, dtype=np.float32) + _pour_offset
                actual_pos = np.asarray(cup_pose[:3], dtype=np.float32)
                actual_q_xyzw = np.asarray(cup_pose[3:7], dtype=np.float32)
                quat_dot = float(
                    np.clip(abs(np.dot(actual_q_xyzw, target_q_xyzw)), 0.0, 1.0)
                )
                orientation_error_deg = float(
                    np.degrees(2.0 * np.arccos(quat_dot))
                )
                logger.info(
                    "newton_mpm_pour: source cup tracking — position={} m, "
                    "target={} m, error={:.4f} m, rotation error={:.2f} deg",
                    np.round(actual_pos, 4).tolist(),
                    np.round(target_pos, 4).tolist(),
                    float(np.linalg.norm(actual_pos - target_pos)),
                    orientation_error_deg,
                )
            if not _drive_enabled:
                return

        destination_pose = (
            state_0.body_q.numpy()[dest_cup_body]
            if external_destination_pose
            else np.r_[dst_pos_zup, dst_quat_xyzw]
        )
        if not np.isfinite(destination_pose).all():
            raise RuntimeError(
                "newton_mpm_pour produced a non-finite destination cup"
            )
        destination_rotation = _quat_to_mat3(destination_pose[3:])
        local = (positions - destination_pose[:3]) @ destination_rotation
        height_fraction = np.clip(
            (local[:, 2] - cup_bottom) / (cup_h - cup_bottom), 0.0, 1.0
        )
        inner_radius = cup_inner_rb + (cup_inner_rt - cup_inner_rb) * height_fraction
        in_destination = (
            (local[:, 2] >= cup_bottom)
            & (local[:, 2] <= cup_h)
            & (np.linalg.norm(local[:, :2], axis=1) <= inner_radius)
        )
        destination_fraction = float(np.mean(in_destination))
        min_fraction = float(
            (cfg.get("verification") or {}).get("min_destination_fraction", 0.35)
        )
        logger.info(
            "newton_mpm_pour: destination captured {}/{} particles ({:.1%})",
            int(in_destination.sum()),
            n_particles,
            destination_fraction,
        )
        bounds_min = positions.min(axis=0)
        bounds_max = positions.max(axis=0)
        if is_dynamic:
            source_rotation = _quat_to_mat3(actual_q_xyzw)
            source_local = (positions - actual_pos) @ source_rotation
            source_height_fraction = np.clip(
                (source_local[:, 2] - cup_bottom) / (cup_h - cup_bottom),
                0.0,
                1.0,
            )
            source_inner_radius = cup_inner_rb + (
                cup_inner_rt - cup_inner_rb
            ) * source_height_fraction
            in_source = (
                (source_local[:, 2] >= cup_bottom)
                & (source_local[:, 2] <= cup_h)
                & (np.linalg.norm(source_local[:, :2], axis=1) <= source_inner_radius)
            )
            logger.info(
                "newton_mpm_pour: source retains {}/{} particles; world bounds "
                "min={} max={} m",
                int(in_source.sum()),
                n_particles,
                np.round(bounds_min, 4).tolist(),
                np.round(bounds_max, 4).tolist(),
            )
        if second is not None:
            other = positions - second
            z = other[:, 2]
            fraction = np.clip((z - cup_bottom) / (cup_h - cup_bottom), 0., 1.)
            radii = cup_inner_rb + (cup_inner_rt - cup_inner_rb) * fraction
            inside = ((z >= cup_bottom) & (z <= cup_h)
                      & (np.linalg.norm(other[:, :2], axis=1) <= radii))
            logger.info("newton_mpm_pour: second cup captured {}/{} particles",
                        int(inside.sum()), n_particles)
            if float(np.mean(inside)) < min_fraction:
                raise RuntimeError("second cup received less than the minimum portion")
        if destination_fraction < min_fraction:
            raise RuntimeError(
                "newton_mpm_pour did not complete the pour: destination captured "
                f"{destination_fraction:.1%}, required {min_fraction:.1%}"
            )

    # Install only after scene construction and before the first caller step.
    # The legacy path has no source guard, file output, or solver wrapper.
    prefix = None
    if valid_csr_prefix:
        from demos.food.newton_mpm_pour.quadrature import ValidCsrPrefix
        prefix = ValidCsrPrefix(mpm_solver, fluid_cfg).install()
        logger.info("newton_mpm_pour: valid CSR prefix enabled; audit={}",
                    fluid_cfg["valid_csr_prefix_audit_directory"])

    def _restore_initial_arrays(target, initial):
        """Restore physical/custom arrays while ignoring solver-added scratch."""
        for name, source_value in initial.__dict__.items():
            target_value = getattr(target, name, None)
            if isinstance(source_value, wp.array):
                if not isinstance(target_value, wp.array):
                    raise RuntimeError(
                        f"reset state lost required array {name!r}"
                    )
                target_value.assign(source_value)
                continue
            if not hasattr(source_value, "__dict__") or not hasattr(
                target_value, "__dict__"
            ):
                continue
            for child_name, child_source in source_value.__dict__.items():
                child_target = getattr(target_value, child_name, None)
                if isinstance(child_source, wp.array):
                    if not isinstance(child_target, wp.array):
                        raise RuntimeError(
                            "reset state lost required array "
                            f"{name}.{child_name}"
                        )
                    child_target.assign(child_source)

    def reset():
        nonlocal _external_source_pose, _external_destination_pose
        _restore_initial_arrays(state_0, _initial_state)
        _restore_initial_arrays(state_1, _initial_state)
        # Public setup resets the solver's previous-collider pose as well as
        # retaining the deliberately kinematic MPM boundary.
        mpm_solver.setup_collider(
            body_mass=wp.zeros_like(model.body_mass),
            body_q=state_0.body_q,
        )
        _coupling_reducer.reset()
        if point_checks is not None:
            point_checks.validate()
            point_checks.status.zero_()
        _external_source_pose = _initial_external_source_pose.copy()
        if _initial_external_destination_pose is not None:
            _external_destination_pose = _initial_external_destination_pose.copy()
        if thermal_sensor is not None:
            thermal_sensor.temperature.assign(_initial_temperature_copy)
            thermal_sensor.errors.zero_()
        for coupling in _last_coupling.values():
            coupling["linear_impulse_world_ns"].fill(0.0)
            coupling["angular_impulse_about_world_origin_nms"].fill(0.0)
            coupling["impulse_sample_count"] = 0

    def coupling_readout():
        # This is the explicit control/diagnostic boundary: one tiny readback
        # per policy interval instead of one full contact readback per MPM
        # substep.  The physics hot path remains device resident.
        linear, angular, counts = _coupling_reducer.numpy()
        for index, name in enumerate(("source", "destination")):
            _last_coupling[name]["linear_impulse_world_ns"] = np.asarray(
                linear[index], dtype=np.float64
            )
            _last_coupling[name][
                "angular_impulse_about_world_origin_nms"
            ] = np.asarray(angular[index], dtype=np.float64)
            _last_coupling[name]["impulse_sample_count"] = int(counts[index])
        result = {
            name: {
                "linear_impulse_world_ns":
                    value["linear_impulse_world_ns"].copy(),
                "angular_impulse_about_world_origin_nms":
                    value["angular_impulse_about_world_origin_nms"].copy(),
                "impulse_sample_count": int(value["impulse_sample_count"]),
            }
            for name, value in _last_coupling.items()
        }
        # Preserve the original source-only keys for older diagnostic callers.
        result.update({
            "linear_impulse_world_ns":
                result["source"]["linear_impulse_world_ns"].copy(),
            "angular_impulse_about_world_origin_nms":
                result["source"][
                    "angular_impulse_about_world_origin_nms"
                ].copy(),
            "impulse_sample_count":
                result["source"]["impulse_sample_count"],
        })
        return result

    def coupling_device_views():
        """Expose the accumulated coupling without a host readback.

        The contact-pour adapter still uses ``coupling_readout`` because its
        MuJoCo bridge consumes host-side wrenches.  A batched RL adapter can use
        these views directly and keep the reduction on the active device.
        """
        linear, angular, counts = _coupling_reducer.torch()
        return {
            "linear_impulse_world_ns": linear,
            "angular_impulse_about_world_origin_nms": angular,
            "impulse_sample_count": counts,
        }

    def numerical_diagnostics():
        from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import INFINITY

        diagnostics = {"valid_csr_prefix": False} if prefix is None else prefix.snapshot()
        diagnostics["integration_ownership"] = {
            "mpm_particle_count": int(model.particle_count),
            "xpbd_enabled": _xpbd_solver is not None,
            "xpbd_particle_count": (int(_xpbd_solver.model.particle_count)
                                    if _xpbd_solver is not None else 0),
        }
        # Newton 1.9 retains particle material arrays and recomputes an active
        # compliance flag on the device. Read extrema only in this diagnostic.
        min_young = float(model.mpm.young_modulus.numpy().min())
        max_hardening = float(model.mpm.hardening.numpy().max())
        actual_hardening_rates = model.mpm.hardening_rate.numpy()
        actual_softening_rates = model.mpm.softening_rate.numpy()
        diagnostics["particle_history"] = {
            "resolved_warmstart_mode": mpm_solver._stress_warmstart,
            "min_young_modulus": min_young,
            "max_hardening": max_hardening,
            "hardening_rate_range": [float(actual_hardening_rates.min()),
                                     float(actual_hardening_rates.max())],
            "softening_rate_range": [float(actual_softening_rates.min()),
                                     float(actual_softening_rates.max())],
            "Jp_tracks_plastic_strain": bool(np.any(actual_hardening_rates != 0.0)
                                             or np.any(actual_softening_rates != 0.0)),
            "infinity_threshold": float(INFINITY),
            # Since 1.9 particle strain updates are unconditional. The rates
            # above separately determine whether those updates change Jp.
            "history_update_active": bool(
                hasattr(mpm_cfg, "volume_recovery_time")
                or mpm_solver._stress_warmstart == "particles"
                or min_young < INFINITY or max_hardening > 0.0
            ),
        }
        diagnostics["volume_recovery"] = volume_recovery_diagnostics(mpm_solver)
        return diagnostics

    def close():
        if prefix is not None:
            prefix.close()

    return DemoSetup(
        dt=frame_dt,
        duration=duration,
        every=every,
        step=step,
        register=register,
        snapshot=snapshot,
        verify=verify,
        close=close,
        runtime_backend=PourReadout(
            model=model,
            state=lambda: state_0,
            thermal_sensor=thermal_sensor,
            source_particle_count=source_particle_count,
            destination_particle_count=destination_particle_count,
            source_cup_body=src_cup_body,
            destination_cup_body=dest_cup_body,
            stirrer_body=stirrer_body,
            hand_motion=hand_motion,
            reset=reset,
            coupling_readout=coupling_readout,
            coupling_device_views=coupling_device_views,
            numerical_diagnostics=numerical_diagnostics,
        ),
    )
