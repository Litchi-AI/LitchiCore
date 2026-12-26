"""Newton VBD triangle-surface dynamics with movable pinned vertices.

This backend is intended for thin shells whose detailed deformation is solved
independently from a coarser rigid carrier.  Selected vertices are kinematically
attached to that carrier, while the remaining mesh participates in Newton's
triangle/edge elasticity and rigid-particle collision pipeline.

All poses use LitchiSim's native ``xyzw`` quaternion convention.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from .base import PhysicsSolver


@wp.kernel
def _add_vertex_forces(
    particle_f: wp.array(dtype=wp.vec3),
    particle_ids: wp.array(dtype=wp.int32),
    forces: wp.array(dtype=wp.vec3),
):
    index = wp.tid()
    particle = particle_ids[index]
    particle_f[particle] = particle_f[particle] + forces[index]


@dataclass(frozen=True, slots=True)
class DeformableSurfaceMaterial:
    """Material and contact parameters for a Newton cloth surface."""

    area_density_kg_m2: float = 0.45
    stretch_stiffness: float = 2.0e4
    area_stiffness: float = 2.0e4
    triangle_damping: float = 25.0
    bending_stiffness: float = 0.08
    bending_damping: float = 0.01
    particle_radius_m: float = 5.0e-4
    contact_stiffness: float = 2.0e5
    contact_damping: float = 2.0e2
    friction: float = 0.55
    anchor_relative_damping_s: float = 0.0


@dataclass(frozen=True, slots=True)
class SpatialSurfaceMaterial:
    """Per-element multipliers and a separate preferred shell geometry.

    The preferred geometry only sets hinge angles; triangle rest edge lengths
    remain those of the supplied initial mesh. This avoids treating the artist
    end pose as a measured stress-free membrane metric.
    """

    area_density_kg_m2: np.ndarray
    particle_radius_m: np.ndarray
    face_stretch_scale: np.ndarray
    face_area_scale: np.ndarray
    vertex_bending_long_scale: np.ndarray
    vertex_bending_cross_scale: np.ndarray
    longitudinal_axis_local: np.ndarray
    preferred_vertices_local: np.ndarray | None = None
    preferred_hinge_weight: float = 1.0

    def __post_init__(self) -> None:
        vertex_count = len(np.asarray(self.area_density_kg_m2))
        face_count = len(np.asarray(self.face_stretch_scale))
        for label in ("area_density_kg_m2", "particle_radius_m",
                      "vertex_bending_long_scale", "vertex_bending_cross_scale"):
            values = np.asarray(getattr(self, label))
            if values.shape != (vertex_count,) or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError(f"{label} must be a positive vertex field")
        for label in ("face_stretch_scale", "face_area_scale"):
            values = np.asarray(getattr(self, label))
            if values.shape != (face_count,) or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError(f"{label} must be a positive face field")
        axis = np.asarray(self.longitudinal_axis_local)
        if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-12:
            raise ValueError("longitudinal_axis_local must be a nonzero 3-vector")
        if self.preferred_vertices_local is not None:
            preferred = np.asarray(self.preferred_vertices_local)
            if preferred.shape != (vertex_count, 3) or not np.isfinite(preferred).all():
                raise ValueError("preferred shell geometry must match vertex order")
        if not np.isfinite(self.preferred_hinge_weight) or not 0 <= self.preferred_hinge_weight <= 1:
            raise ValueError("preferred hinge weight must be in [0, 1]")


def signed_hinge_angles(vertices: np.ndarray, edge_indices: np.ndarray) -> np.ndarray:
    """Newton's signed (opposite-1, opposite-2, edge-1, edge-2) convention."""
    points = np.asarray(vertices, dtype=np.float64)
    edges = np.asarray(edge_indices, dtype=np.int32).reshape(-1, 4)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("hinge geometry must be finite (V, 3)")
    if np.any(edges[:, 2:] < 0) or np.any(edges >= len(points)):
        raise ValueError("hinge edge index is invalid")
    result = np.zeros(len(edges), dtype=np.float64)
    valid = (edges[:, 0] >= 0) & (edges[:, 1] >= 0)
    if not np.any(valid):
        return result
    i, j, k, l = edges[valid].T
    x1, x2, x3, x4 = points[i], points[j], points[k], points[l]

    def normalized(x: np.ndarray) -> np.ndarray:
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    n1 = normalized(np.cross(x3-x1, x4-x1))
    n2 = normalized(np.cross(x4-x2, x3-x2))
    e = normalized(x4-x3)
    cosine = np.clip(np.einsum("ij,ij->i", n1, n2), -1., 1.)
    sine = np.einsum("ij,ij->i", np.cross(n1, n2), e)
    result[valid] = np.arctan2(sine, cosine)
    return result


def interpolate_hinge_angles(initial: np.ndarray, preferred: np.ndarray,
                             weight: float) -> np.ndarray:
    """Blend signed rest angles along the shortest path across the Ã‚Â±pi seam."""
    initial = np.asarray(initial, dtype=np.float64)
    preferred = np.asarray(preferred, dtype=np.float64)
    if (initial.shape != preferred.shape or not np.isfinite(initial).all()
            or not np.isfinite(preferred).all() or not 0 <= weight <= 1):
        raise ValueError("hinge angle blend needs finite equal arrays and weight in [0, 1]")
    delta = np.arctan2(np.sin(preferred-initial), np.cos(preferred-initial))
    return initial + weight*delta


def apply_spatial_surface_material(builder, vertices: np.ndarray, faces: np.ndarray,
                                   spatial: SpatialSurfaceMaterial,
                                   material: DeformableSurfaceMaterial, *,
                                   particle_start: int = 0, triangle_start: int = 0,
                                   edge_start: int = 0) -> None:
    """Replace Newton's uniform cloth arrays before graph coloring/finalize."""
    points = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int32)
    if (points.shape != (len(spatial.area_density_kg_m2), 3)
            or triangles.shape != (len(spatial.face_stretch_scale), 3)
            or triangles.min() < 0 or triangles.max() >= len(points)):
        raise ValueError("spatial fields do not match the surface topology")
    face_points = points[triangles]
    area = np.linalg.norm(np.cross(face_points[:, 1]-face_points[:, 0],
                                   face_points[:, 2]-face_points[:, 0]), axis=1)/2
    if np.any(area <= 0):
        raise ValueError("spatial mass requires positive triangle areas")
    face_density = np.asarray(spatial.area_density_kg_m2)[triangles].mean(axis=1)
    masses = np.zeros(len(points), dtype=np.float64)
    np.add.at(masses, triangles.ravel(), np.repeat(area*face_density/3, 3))
    if np.any(masses <= 0):
        raise ValueError("spatial mass leaves an isolated vertex")
    for v in range(len(points)):
        builder.particle_mass[particle_start+v] = float(masses[v])
        builder.particle_radius[particle_start+v] = float(spatial.particle_radius_m[v])
    for f in range(len(triangles)):
        builder.tri_materials[triangle_start+f] = (
            float(material.stretch_stiffness*spatial.face_stretch_scale[f]),
            float(material.area_stiffness*spatial.face_area_scale[f]),
            float(material.triangle_damping), 0., 0.)
    edges = np.asarray(builder.edge_indices[edge_start:], dtype=np.int32).reshape(-1, 4)
    local_edges = edges-particle_start
    local_edges[edges < 0] = -1
    if spatial.preferred_vertices_local is not None:
        initial_angles = signed_hinge_angles(points, local_edges)
        preferred_angles = signed_hinge_angles(spatial.preferred_vertices_local, local_edges)
        angles = interpolate_hinge_angles(
            initial_angles, preferred_angles, spatial.preferred_hinge_weight)
        for offset, angle in enumerate(angles):
            builder.edge_rest_angle[edge_start+offset] = float(angle)
    axis = np.asarray(spatial.longitudinal_axis_local, dtype=float)
    axis /= np.linalg.norm(axis)
    for offset, (i, j, k, l) in enumerate(local_edges):
        direction = points[l]-points[k]
        direction /= np.linalg.norm(direction)
        align2 = float(np.dot(direction, axis)**2)
        incident = np.array([v for v in (i, j, k, l) if v >= 0], dtype=np.int32)
        along = float(np.mean(spatial.vertex_bending_long_scale[incident]))
        across = float(np.mean(spatial.vertex_bending_cross_scale[incident]))
        bending = material.bending_stiffness * (along*(1-align2)+across*align2)
        builder.edge_bending_properties[edge_start+offset] = (
            float(bending), float(material.bending_damping))


@dataclass(frozen=True, slots=True)
class BoxColliderSpec:
    """Static or kinematic box collider."""

    name: str
    half_extents: tuple[float, float, float]
    position: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    kinematic: bool = False


@dataclass(frozen=True, slots=True)
class MeshColliderSpec:
    """Static or kinematic triangle-mesh collider."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    position: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    kinematic: bool = False


@dataclass(frozen=True, slots=True)
class SurfaceAttachmentSpec:
    """Implicit VBD springs to zero-mass points moving with the anchor pose.

    The points start at the supplied local surface positions, giving each
    spring zero rest length.  Stiffness can be changed at runtime for cohesive
    damage without altering the permanent root pins.
    """

    vertex_ids: np.ndarray
    anchor_positions_local: np.ndarray
    stiffness_N_m: np.ndarray
    damping_N_s_m: np.ndarray


def _validated_pose(
    position: Iterable[float], quaternion_xyzw: Iterable[float]
) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(tuple(position), dtype=np.float64)
    quat = np.asarray(tuple(quaternion_xyzw), dtype=np.float64)
    if pos.shape != (3,) or quat.shape != (4,):
        raise ValueError("pose must contain a 3-vector and an xyzw quaternion")
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(pos).all() or not math.isfinite(norm) or norm <= 1.0e-12:
        raise ValueError("pose values must be finite and quaternion nonzero")
    return pos, quat / norm


def _world_vertices(
    local_vertices: np.ndarray, position: np.ndarray, quaternion_xyzw: np.ndarray
) -> np.ndarray:
    return (
        Rotation.from_quat(quaternion_xyzw).apply(local_vertices) + position
    ).astype(np.float32)


class NewtonDeformableSurfaceSolver(PhysicsSolver):
    """Solve a fixed-topology elastic triangle surface with VBD.

    ``pinned_vertex_ids`` remain part of the elastic mesh, but have zero
    inverse mass and are driven by :meth:`set_anchor_pose`.  Kinematic box
    colliders can be updated independently, which is useful for robot-held
    tools acting on a soft shell.
    """

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        pinned_vertex_ids: Iterable[int],
        *,
        initial_position: Iterable[float],
        initial_quaternion_xyzw: Iterable[float],
        colliders: Iterable[BoxColliderSpec | MeshColliderSpec],
        material: DeformableSurfaceMaterial = DeformableSurfaceMaterial(),
        dt: float = 1.0 / 240.0,
        substeps: int = 4,
        iterations: int = 12,
        gravity: Iterable[float] = (0.0, 0.0, -9.81),
        self_contact: bool = False,
        self_contact_rest_exclusion_radius_m: float = 0.0,
        soft_contact_stiffness: float | None = None,
        deterministic_soft_contacts: bool = False,
        full_surface_contact: bool = False,
        sdf_cache_dir: str | Path | None = None,
        attachments: SurfaceAttachmentSpec | None = None,
        spatial_material: SpatialSurfaceMaterial | None = None,
        additional_vertex_mass_kg: np.ndarray | None = None,
    ) -> None:
        import newton

        local_vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        triangle_faces = np.ascontiguousarray(faces, dtype=np.int32)
        if local_vertices.ndim != 2 or local_vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (N, 3)")
        if triangle_faces.ndim != 2 or triangle_faces.shape[1] != 3:
            raise ValueError("faces must have shape (M, 3)")
        if len(local_vertices) == 0 or len(triangle_faces) == 0:
            raise ValueError("deformable surface must contain vertices and faces")
        if not np.isfinite(local_vertices).all():
            raise ValueError("surface vertices must be finite")
        if triangle_faces.min() < 0 or triangle_faces.max() >= len(local_vertices):
            raise ValueError("surface faces contain an invalid vertex index")

        pins = np.unique(np.asarray(tuple(pinned_vertex_ids), dtype=np.int32))
        if pins.size and (pins.min() < 0 or pins.max() >= len(local_vertices)):
            raise ValueError("pinned_vertex_ids contain an invalid vertex index")
        added_mass = None
        if additional_vertex_mass_kg is not None:
            added_mass = np.asarray(additional_vertex_mass_kg, dtype=np.float64)
            if (added_mass.shape != (len(local_vertices),)
                    or not np.isfinite(added_mass).all() or np.any(added_mass < 0)):
                raise ValueError("additional vertex mass must be finite nonnegative kg per vertex")
        self.dt = float(dt)
        self.substeps = int(substeps)
        if self.dt <= 0.0 or self.substeps <= 0 or iterations <= 0:
            raise ValueError("dt, substeps, and iterations must be positive")
        if (not math.isfinite(self_contact_rest_exclusion_radius_m)
                or self_contact_rest_exclusion_radius_m < 0.0):
            raise ValueError("self-contact rest exclusion radius must be finite and non-negative")
        if (soft_contact_stiffness is not None and
                (not math.isfinite(soft_contact_stiffness) or soft_contact_stiffness <= 0)):
            raise ValueError("soft contact stiffness must be finite and positive")
        self._sub_dt = self.dt / self.substeps
        self._local_vertices = local_vertices
        self._faces = triangle_faces
        self._pins = pins
        self._free_vertices = np.setdiff1d(
            np.arange(len(local_vertices), dtype=np.int32), pins, assume_unique=True
        )
        self._anchor_relative_damping_s = float(material.anchor_relative_damping_s)
        self._deterministic_soft_contacts = bool(deterministic_soft_contacts)
        if (
            not math.isfinite(self._anchor_relative_damping_s)
            or self._anchor_relative_damping_s < 0.0
        ):
            raise ValueError("anchor_relative_damping_s must be finite and non-negative")
        self._anchor_position, self._anchor_quaternion = _validated_pose(
            initial_position, initial_quaternion_xyzw
        )
        self._previous_rigid_positions = _world_vertices(
            local_vertices, self._anchor_position, self._anchor_quaternion
        )
        self._previous_pin_positions = _world_vertices(
            local_vertices[pins], self._anchor_position, self._anchor_quaternion
        )
        self._pin_position_override: np.ndarray | None = None

        builder = newton.ModelBuilder()
        builder.gravity = tuple(float(value) for value in gravity)
        builder.default_shape_cfg.ke = float(material.contact_stiffness)
        builder.default_shape_cfg.kd = float(material.contact_damping)
        builder.default_shape_cfg.mu = float(material.friction)

        self._surface_start = int(builder.particle_count)
        triangle_start = int(builder.tri_count)
        edge_start = int(builder.edge_count)
        builder.add_cloth_mesh(
            pos=wp.vec3(*self._anchor_position),
            rot=wp.quat(*self._anchor_quaternion),
            scale=1.0,
            vel=wp.vec3(0.0, 0.0, 0.0),
            vertices=local_vertices.tolist(),
            indices=triangle_faces.reshape(-1).tolist(),
            density=float(material.area_density_kg_m2),
            tri_ke=float(material.stretch_stiffness),
            tri_ka=float(material.area_stiffness),
            tri_kd=float(material.triangle_damping),
            edge_ke=float(material.bending_stiffness),
            edge_kd=float(material.bending_damping),
            particle_radius=float(material.particle_radius_m),
            validate_mesh=False,
            label="deformable_surface",
        )
        self._surface_stop = int(builder.particle_count)
        if spatial_material is not None:
            apply_spatial_surface_material(builder, local_vertices, triangle_faces,
                                           spatial_material, material,
                                           particle_start=self._surface_start,
                                           triangle_start=triangle_start,
                                           edge_start=edge_start)
        if added_mass is not None:
            # Add inertial and gravitational mass together, before pin masses
            # are saved. This also preserves the total mass on pin release.
            for vertex_id, mass_kg in enumerate(added_mass):
                builder.particle_mass[self._surface_start + vertex_id] += float(mass_kg)
        self._pin_original_masses = np.asarray(
            [builder.particle_mass[self._surface_start + int(vertex_id)] for vertex_id in pins],
            dtype=np.float32,
        )
        for vertex_id in pins:
            builder.particle_mass[self._surface_start + int(vertex_id)] = 0.0

        self._attachment_ids: np.ndarray | None = None
        self._attachment_local: np.ndarray | None = None
        self._attachment_particles: np.ndarray | None = None
        self._attachment_spring_start: int | None = None
        self._previous_attachment_positions: np.ndarray | None = None
        self._attachment_position_override: np.ndarray | None = None
        if attachments is not None:
            ids = np.asarray(attachments.vertex_ids, dtype=np.int32)
            local = np.asarray(attachments.anchor_positions_local, dtype=np.float32)
            stiffness = np.asarray(attachments.stiffness_N_m, dtype=np.float32)
            damping = np.asarray(attachments.damping_N_s_m, dtype=np.float32)
            if (ids.ndim != 1 or len(ids) == 0 or ids.min() < 0
                    or ids.max() >= len(local_vertices) or len(np.unique(ids)) != len(ids)
                    or np.intersect1d(ids, pins).size
                    or local.shape != (len(ids), 3)
                    or stiffness.shape != (len(ids),) or damping.shape != (len(ids),)
                    or not np.isfinite(local).all() or not np.isfinite(stiffness).all()
                    or not np.isfinite(damping).all() or np.any(stiffness < 0)
                    or np.any(damping < 0)):
                raise ValueError("attachments require distinct free vertex IDs and finite SI coefficients")
            world = _world_vertices(local, self._anchor_position, self._anchor_quaternion)
            start = int(builder.particle_count)
            builder.add_particles(pos=world.tolist(), vel=[(0.0, 0.0, 0.0)]*len(ids),
                                  mass=[0.0]*len(ids), radius=[0.0]*len(ids))
            spring_start = int(builder.spring_count)
            for offset, vertex_id in enumerate(ids):
                builder.add_spring(self._surface_start + int(vertex_id), start + offset,
                                   float(stiffness[offset]), float(damping[offset]), 0.0)
            self._attachment_ids = ids
            self._attachment_local = local
            self._attachment_particles = np.arange(start, start+len(ids), dtype=np.int32)
            self._attachment_spring_start = spring_start
            self._previous_attachment_positions = world

        collider_cfg = newton.ModelBuilder.ShapeConfig(
            density=1000.0,
            ke=float(material.contact_stiffness),
            kd=float(material.contact_damping),
            mu=float(material.friction),
            has_shape_collision=True,
            has_particle_collision=True,
        )
        if full_surface_contact:
            collider_cfg.configure_sdf(force_sdf=True)
        self._kinematic_bodies: dict[str, int] = {}
        self._collider_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._mesh_colliders: dict[str, tuple[int, object]] = {}
        self._full_surface_contact = bool(full_surface_contact)
        for spec in colliders:
            position, quaternion = _validated_pose(
                spec.position, spec.quaternion_xyzw
            )
            body = -1
            xform = wp.transform(wp.vec3(*position), wp.quat(*quaternion))
            if spec.kinematic:
                body = builder.add_body(
                    xform=xform,
                    is_kinematic=True,
                    label=spec.name,
                )
                self._kinematic_bodies[spec.name] = int(body)
                self._collider_poses[spec.name] = (position, quaternion)
                shape_xform = wp.transform_identity()
            else:
                shape_xform = xform
            if isinstance(spec, BoxColliderSpec):
                half_extents = np.asarray(spec.half_extents, dtype=np.float64)
                if (
                    half_extents.shape != (3,)
                    or not np.isfinite(half_extents).all()
                    or np.any(half_extents <= 0.0)
                ):
                    raise ValueError(
                        f"collider {spec.name!r} has invalid half extents"
                    )
                builder.add_shape_box(
                    body=body,
                    xform=shape_xform,
                    hx=float(half_extents[0]),
                    hy=float(half_extents[1]),
                    hz=float(half_extents[2]),
                    cfg=collider_cfg,
                    label=spec.name,
                )
            else:
                mesh_vertices = np.asarray(spec.vertices, dtype=np.float32)
                mesh_faces = np.asarray(spec.faces, dtype=np.int32)
                if (
                    mesh_vertices.ndim != 2
                    or mesh_vertices.shape[1] != 3
                    or mesh_faces.ndim != 2
                    or mesh_faces.shape[1] != 3
                ):
                    raise ValueError(
                        f"collider {spec.name!r} must be a triangle mesh"
                    )
                mesh = newton.Mesh(
                    mesh_vertices,
                    mesh_faces.reshape(-1),
                    compute_inertia=False,
                    is_solid=True,
                )
                if full_surface_contact:
                    mesh.build_sdf(max_resolution=96, margin=.01,
                                   narrow_band_range=(-.01, .01),
                                   cache_dir=sdf_cache_dir)
                shape_id = builder.add_shape_mesh(
                    body=body,
                    xform=shape_xform,
                    mesh=mesh,
                    cfg=collider_cfg,
                    label=spec.name,
                )
                self._mesh_colliders[spec.name] = (int(shape_id), mesh)

        builder.color()
        self.model = builder.finalize()
        if soft_contact_stiffness is not None:
            # Newton's particle-side stiffness is independent of each rigid
            # shape material; it also governs cloth self-contact.
            self.model.soft_contact_ke = float(soft_contact_stiffness)
        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=int(iterations),
            particle_enable_self_contact=bool(self_contact),
            particle_self_contact_radius=float(material.particle_radius_m),
            particle_self_contact_margin=1.5 * float(material.particle_radius_m),
            particle_rest_shape_contact_exclusion_radius=float(
                self_contact_rest_exclusion_radius_m),
            particle_collision_detection_interval=1,
            deterministic=(wp.DeterministicMode.RUN_TO_RUN
                           if self._deterministic_soft_contacts else None),
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        # The rigid scene is prescribed. Rigid-rigid pairs among the many hand
        # links cannot affect the deformable surface and can exhaust Newton's
        # contact buffer; retain all rigid-soft pairs for the peel.
        self._collision_pipeline = newton.CollisionPipeline(
            self.model, include_static_kinematic_pairs=False,
            enable_rigid_soft_full_surface_contact=bool(full_surface_contact),
            deterministic=self._deterministic_soft_contacts)
        self.contacts = self._collision_pipeline.contacts()
        self._external_particle_ids: wp.array | None = None
        self._external_forces: wp.array | None = None
        self._constrained_vertices: np.ndarray | None = None
        self._constrained_positions: np.ndarray | None = None

    @property
    def faces(self) -> np.ndarray:
        return self._faces.copy()

    @property
    def pinned_vertex_ids(self) -> np.ndarray:
        return self._pins.copy()

    def set_anchor_pose(
        self, position: Iterable[float], quaternion_xyzw: Iterable[float]
    ) -> None:
        self._anchor_position, self._anchor_quaternion = _validated_pose(
            position, quaternion_xyzw
        )

    def set_pin_positions_world(self, positions_world: np.ndarray) -> None:
        """Prescribe each current grip point independently in world metres."""
        positions = np.asarray(positions_world, dtype=np.float32)
        if positions.shape != (len(self._pins), 3) or not np.isfinite(positions).all():
            raise ValueError("pin positions must be finite (current_pin_count, 3)")
        self._pin_position_override = np.ascontiguousarray(positions)

    def release_pins(self) -> None:
        """Release all current grip points back into the elastic mass system."""
        if len(self._pins) == 0:
            return
        particle_ids = self._surface_start + self._pins
        mass = self.model.particle_mass.numpy()
        inverse_mass = self.model.particle_inv_mass.numpy()
        mass[particle_ids] = self._pin_original_masses
        inverse_mass[particle_ids] = 1.0 / self._pin_original_masses
        self.model.particle_mass.assign(mass)
        self.model.particle_inv_mass.assign(inverse_mass)
        self._pins = np.empty(0, dtype=np.int32)
        self._free_vertices = np.arange(len(self._local_vertices), dtype=np.int32)
        self._previous_pin_positions = np.empty((0, 3), dtype=np.float32)
        self._pin_position_override = None

    def set_collider_pose(
        self,
        name: str,
        position: Iterable[float],
        quaternion_xyzw: Iterable[float],
    ) -> None:
        if name not in self._kinematic_bodies:
            raise KeyError(f"unknown kinematic collider {name!r}")
        self._collider_poses[name] = _validated_pose(position, quaternion_xyzw)

    def set_vertex_forces(
        self, vertex_ids: Iterable[int], forces_world: np.ndarray
    ) -> None:
        """Set world-space forces applied to selected surface vertices."""

        ids = np.asarray(tuple(vertex_ids), dtype=np.int32)
        forces = np.asarray(forces_world, dtype=np.float32)
        if ids.ndim != 1 or forces.shape != (len(ids), 3):
            raise ValueError("vertex forces require ids (N,) and forces (N, 3)")
        if len(ids) and (ids.min() < 0 or ids.max() >= len(self._local_vertices)):
            raise ValueError("vertex force contains an invalid surface vertex id")
        if not np.isfinite(forces).all():
            raise ValueError("vertex forces must be finite")
        if len(ids) == 0:
            self._external_particle_ids = None
            self._external_forces = None
            return
        self._external_particle_ids = wp.array(
            self._surface_start + ids,
            dtype=wp.int32,
            device=self.model.device,
        )
        self._external_forces = wp.array(
            forces,
            dtype=wp.vec3,
            device=self.model.device,
        )

    def set_collider_vertices_local(self, name: str, positions: np.ndarray,
                                    velocities: np.ndarray) -> None:
        """Drive a fixed-topology mesh skin with exact local points and m/s.

        Refit the Warp mesh and update broad-phase bounds. Cached SDFs are
        immutable, so deforming skins use the native triangle contact path.
        """
        if name not in self._mesh_colliders:
            raise KeyError(f"unknown mesh collider {name!r}")
        if self._full_surface_contact:
            raise ValueError("deforming mesh colliders cannot use a cached SDF")
        shape_id, geometry = self._mesh_colliders[name]
        points = np.asarray(positions, dtype=np.float32)
        speed = np.asarray(velocities, dtype=np.float32)
        if (points.shape != geometry.vertices.shape or speed.shape != points.shape
                or not np.isfinite(points).all() or not np.isfinite(speed).all()):
            raise ValueError("collider points and velocities must be finite (V, 3)")
        geometry.mesh.points.assign(points)
        geometry.mesh.velocities.assign(speed)
        geometry.mesh.refit()
        for field, value in (("shape_collision_aabb_lower", points.min(axis=0)),
                             ("shape_collision_aabb_upper", points.max(axis=0)),
                             ("shape_collision_radius", np.linalg.norm(points, axis=1).max())):
            array = getattr(self.model, field)
            values = array.numpy()
            values[shape_id] = value
            array.assign(values)

    def set_attachment_stiffness(self, stiffness_N_m: np.ndarray) -> None:
        """Update implicit attachment stiffness, e.g. after bond damage."""
        if self._attachment_ids is None or self._attachment_spring_start is None:
            raise ValueError("this surface has no spring attachments")
        values = np.asarray(stiffness_N_m, dtype=np.float32)
        if (values.shape != (len(self._attachment_ids),)
                or not np.isfinite(values).all() or np.any(values < 0)):
            raise ValueError("attachment stiffness must be finite nonnegative N/m")
        all_stiffness = self.model.spring_stiffness.numpy()
        start = self._attachment_spring_start
        all_stiffness[start:start+len(values)] = values
        self.model.spring_stiffness.assign(all_stiffness)

    def set_attachment_positions_world(self, positions_world: np.ndarray) -> None:
        """Prescribe each spring anchor position in the solver's world frame."""
        if self._attachment_ids is None:
            raise ValueError("this surface has no spring attachments")
        positions = np.asarray(positions_world, dtype=np.float32)
        if (positions.shape != (len(self._attachment_ids), 3)
                or not np.isfinite(positions).all()):
            raise ValueError("attachment positions must be finite (attachment_count, 3)")
        self._attachment_position_override = np.ascontiguousarray(positions)

    def constrain_vertices(
        self, vertex_ids: Iterable[int], positions_world: np.ndarray
    ) -> None:
        """Adhere selected vertices to fixed world-space contact positions.

        This is a persistent kinematic boundary intended for constraints that
        arise during the solve, such as a sealed rim adhering to a wall. The
        rest of the surface remains dynamic and continues to deform.
        """

        ids = np.unique(np.asarray(tuple(vertex_ids), dtype=np.int32))
        positions = np.asarray(positions_world, dtype=np.float32)
        if ids.ndim != 1 or len(ids) == 0 or positions.shape != (len(ids), 3):
            raise ValueError("vertex constraints require ids (N,) and positions (N, 3)")
        if ids.min() < 0 or ids.max() >= len(self._local_vertices):
            raise ValueError("vertex constraint contains an invalid surface vertex id")
        if np.intersect1d(ids, self._pins).size:
            raise ValueError("vertex constraints must not overlap anchor pins")
        if not np.isfinite(positions).all():
            raise ValueError("vertex constraint positions must be finite")
        if self._constrained_vertices is not None and not np.array_equal(
            ids, self._constrained_vertices
        ):
            raise ValueError("the constrained vertex set cannot change after activation")
        if self._constrained_vertices is None:
            particle_ids = self._surface_start + ids
            mass = self.model.particle_mass.numpy()
            inverse_mass = self.model.particle_inv_mass.numpy()
            mass[particle_ids] = 0.0
            inverse_mass[particle_ids] = 0.0
            self.model.particle_mass.assign(mass)
            self.model.particle_inv_mass.assign(inverse_mass)
            self._constrained_vertices = ids
        self._constrained_positions = np.ascontiguousarray(positions)

    def _drive_kinematics(self) -> None:
        rigid_positions = _world_vertices(
            self._local_vertices,
            self._anchor_position,
            self._anchor_quaternion,
        )
        rigid_velocities = (
            (rigid_positions - self._previous_rigid_positions) / self.dt
        ).astype(np.float32)
        pin_positions = (rigid_positions[self._pins] if self._pin_position_override is None
                         else self._pin_position_override)
        pin_velocities = (
            (pin_positions - self._previous_pin_positions) / self.dt
        ).astype(np.float32)
        q = self.state_0.particle_q.numpy()
        qd = self.state_0.particle_qd.numpy()
        if self._anchor_relative_damping_s > 0.0 and len(self._free_vertices):
            retention = math.exp(-self._anchor_relative_damping_s * self.dt)
            free_particles = self._surface_start + self._free_vertices
            target_velocity = rigid_velocities[self._free_vertices]
            qd[free_particles] = target_velocity + retention * (
                qd[free_particles] - target_velocity
            )
        particle_ids = self._surface_start + self._pins
        q[particle_ids] = pin_positions
        qd[particle_ids] = pin_velocities
        if self._attachment_particles is not None:
            attachment_positions = (self._attachment_position_override
                if self._attachment_position_override is not None else _world_vertices(
                    self._attachment_local, self._anchor_position, self._anchor_quaternion))
            attachment_velocities = ((attachment_positions-self._previous_attachment_positions)
                                     / self.dt).astype(np.float32)
            q[self._attachment_particles] = attachment_positions
            qd[self._attachment_particles] = attachment_velocities
            self._previous_attachment_positions = attachment_positions
        if self._constrained_vertices is not None:
            constrained_particles = self._surface_start + self._constrained_vertices
            q[constrained_particles] = self._constrained_positions
            qd[constrained_particles] = 0.0
        self.state_0.particle_q.assign(q)
        self.state_0.particle_qd.assign(qd)
        self._previous_rigid_positions = rigid_positions
        self._previous_pin_positions = pin_positions

        if self._kinematic_bodies:
            body_q = self.state_0.body_q.numpy()
            body_qd = self.state_0.body_qd.numpy()
            for name, body in self._kinematic_bodies.items():
                position, quaternion = self._collider_poses[name]
                previous = np.asarray(body_q[body, :3], dtype=np.float64)
                previous_rotation = Rotation.from_quat(body_q[body, 3:7])
                angular_velocity = (Rotation.from_quat(quaternion)
                                    * previous_rotation.inv()).as_rotvec() / self.dt
                body_q[body, :3] = position
                body_q[body, 3:7] = quaternion
                body_qd[body, :3] = (position - previous) / self.dt
                body_qd[body, 3:6] = angular_velocity
            self.state_0.body_q.assign(body_q)
            self.state_0.body_qd.assign(body_qd)

    def step(self) -> None:
        self._drive_kinematics()
        for _ in range(self.substeps):
            self.state_0.clear_forces()
            if self._external_particle_ids is not None:
                wp.launch(
                    _add_vertex_forces,
                    dim=len(self._external_particle_ids),
                    inputs=[
                        self.state_0.particle_f,
                        self._external_particle_ids,
                        self._external_forces,
                    ],
                    device=self.model.device,
                )
            self._collision_pipeline.collide(self.state_0, self.contacts)
            if self._deterministic_soft_contacts:
                self._sort_soft_contacts()
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self._sub_dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _sort_soft_contacts(self) -> None:
        """Canonicalize rigid-soft records before VBD's contact accumulation.

        Newton's deterministic pipeline sorts rigid contacts, while its soft
        SDF passes append in GPU thread order. The forward solve does not use
        the differentiable replay tids, so sorting these seven record fields
        together is valid for this no-gradient backend.
        """
        count = int(self.contacts.soft_contact_count.numpy()[0])
        if count > self.contacts.soft_contact_max:
            raise RuntimeError("soft contact buffer overflow during deterministic solve")
        if count < 2:
            return
        indices = self.contacts.soft_contact_indices.numpy()[:count]
        shapes = self.contacts.soft_contact_shape.numpy()[:count]
        positions = self.contacts.soft_contact_body_pos.numpy()[:count]
        order = np.lexsort((positions[:, 2], positions[:, 1], positions[:, 0],
                            indices[:, 2], indices[:, 1], indices[:, 0], shapes))
        if np.array_equal(order, np.arange(count)):
            return
        for name in ("soft_contact_particle", "soft_contact_indices",
                     "soft_contact_barycentric", "soft_contact_shape",
                     "soft_contact_body_pos", "soft_contact_body_vel",
                     "soft_contact_normal"):
            array = getattr(self.contacts, name)
            values = array.numpy()
            values[:count] = values[order]
            array.assign(values)

    def project_kinematic_soft_contacts(
        self, shape_names: Iterable[str], *, iterations: int = 3,
        clearance_m: float = 0.0,
        preserve_self_contact: bool = False,
        correction_limiter: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> dict[str, float | int]:
        """Resolve selected rigid-soft gaps as unilateral position constraints.

        Newton's soft penalty can leave a moving rigid link inside a heavily
        bonded shell. This postsolve Gauss-Seidel pass uses Newton's own
        particle/edge/face contacts and half-thickness offsets. It does not
        invent new contact pairs or move pinned vertices. Call after any
        material-strain projection, which may otherwise undo contact.
        """
        selected_names = set(shape_names)
        if not selected_names or iterations < 1 or not math.isfinite(clearance_m) or clearance_m < 0:
            raise ValueError("contact projection needs shape names, iterations and finite clearance")
        self._collision_pipeline.collide(self.state_0, self.contacts)
        if self._deterministic_soft_contacts:
            self._sort_soft_contacts()
        generated = int(self.contacts.soft_contact_count.numpy()[0])
        capacity = int(self.contacts.soft_contact_max)
        if generated > capacity:
            raise RuntimeError(f"soft contact buffer overflow: {generated} > {capacity}")
        if generated == 0:
            return {"contacts": 0, "projected": 0, "max_depth_m": 0.0,
                    "max_displacement_m": 0.0}
        labels = self.model.shape_label
        shape_ids = self.contacts.soft_contact_shape.numpy()[:generated]
        selected = np.flatnonzero(np.fromiter(
            (labels[int(shape)] in selected_names for shape in shape_ids),
            dtype=bool, count=generated))
        if not len(selected):
            return {"contacts": 0, "projected": 0, "max_depth_m": 0.0,
                    "max_displacement_m": 0.0}
        corners = self.contacts.soft_contact_indices.numpy()[selected].astype(np.int32)
        weights = self.contacts.soft_contact_barycentric.numpy()[selected].astype(np.float64)
        normals = self.contacts.soft_contact_normal.numpy()[selected].astype(np.float64)
        body_points = self.contacts.soft_contact_body_pos.numpy()[selected].astype(np.float64)
        shape = shape_ids[selected].astype(np.int32)
        body = self.model.shape_body.numpy()[shape].astype(np.int32)
        margin = self.model.shape_margin.numpy()[shape].astype(np.float64)
        body_q = self.state_0.body_q.numpy()
        rigid_points = body_points.copy()
        for body_id in np.unique(body[body >= 0]):
            mask = body == body_id
            pose = body_q[int(body_id)]
            rigid_points[mask] = Rotation.from_quat(pose[3:7]).apply(
                body_points[mask]) + pose[:3]
        radii = self.model.particle_radius.numpy().astype(np.float64)
        inverse_mass = self.model.particle_inv_mass.numpy().astype(np.float64)
        q = self.state_0.particle_q.numpy().copy()
        before = q[self._surface_start:self._surface_stop].copy()
        max_depth, projected = 0.0, 0
        for _ in range(iterations):
            for row, ids in enumerate(corners):
                valid = (ids >= self._surface_start) & (ids < self._surface_stop)
                if not valid.any():
                    continue
                ids = ids[valid]
                bary = weights[row, valid]
                inv_mass = inverse_mass[ids]
                denominator = float(np.dot(bary*bary, inv_mass))
                if denominator <= 1e-20:
                    continue
                normal = normals[row]
                normal_length = float(np.linalg.norm(normal))
                if normal_length <= 1e-12:
                    continue
                normal = normal / normal_length
                contact_point = np.einsum("i,ij->j", bary, q[ids])
                depth = (float(np.max(radii[ids])) + margin[row] + clearance_m
                         - float(np.dot(normal, contact_point-rigid_points[row])))
                if depth <= 0:
                    continue
                max_depth = max(max_depth, depth)
                displacement = (depth / denominator) * bary * inv_mass
                q[ids] += displacement[:, None] * normal
                projected += 1
            if preserve_self_contact:
                q[self._surface_start:self._surface_stop] = (
                    (correction_limiter or self.collision_limited_surface_positions_world)(
                        q[self._surface_start:self._surface_stop]))
                self.state_0.particle_q.assign(q)
        delta = q[self._surface_start:self._surface_stop] - before
        self.state_0.particle_q.assign(q)
        return {"contacts": int(len(selected)), "projected": projected,
                "max_depth_m": max_depth,
                "max_displacement_m": float(np.linalg.norm(delta, axis=1).max())}

    def vertices_world(self) -> np.ndarray:
        return np.asarray(
            self.state_0.particle_q.numpy()[self._surface_start : self._surface_stop],
            dtype=np.float32,
        ).copy()

    def set_self_contact_exclusion_filters(
        self, vertex_triangle: dict[int, Iterable[int]], edge_edge: dict[int, Iterable[int]],
        *, native_rest_radius_m: float,
    ) -> None:
        """Replace self-contact exclusion tables before running a trajectory.

        Rows use Newton particle/edge IDs and contain triangle/edge IDs. This
        permits geometry-specific neighborhoods while retaining Newton's own
        contact detection, forces and conservative displacement bounds.
        """
        if not self.solver.particle_enable_self_contact:
            raise ValueError("self-contact filters require enabled self contact")
        if not math.isfinite(native_rest_radius_m) or native_rest_radius_m < 0:
            raise ValueError("native rest exclusion radius must be finite and nonnegative")

        def csr(mapping, row_count, value_count):
            rows = [set() for _ in range(row_count)]
            for row, values in mapping.items():
                if not isinstance(row, (int, np.integer)) or not 0 <= row < row_count:
                    raise ValueError("contact exclusion row is out of range")
                for value in values:
                    if not isinstance(value, (int, np.integer)) or not 0 <= value < value_count:
                        raise ValueError("contact exclusion primitive is out of range")
                    rows[int(row)].add(int(value))
            offsets = np.r_[0, np.cumsum([len(row) for row in rows])].astype(np.int32)
            flat = np.asarray([value for row in rows for value in sorted(row)], dtype=np.int32)
            return (wp.array(flat, dtype=wp.int32, device=self.model.device),
                    wp.array(offsets, dtype=wp.int32, device=self.model.device))

        vt, vt_offsets = csr(vertex_triangle, self.model.particle_count, self.model.tri_count)
        ee, ee_offsets = csr(edge_edge, self.model.edge_count, self.model.edge_count)
        self.solver.trimesh_collision_detector.set_collision_filter_list(vt, vt_offsets, ee, ee_offsets)
        self.solver.particle_rest_shape_contact_exclusion_radius = float(native_rest_radius_m)

    def collision_limited_surface_positions_world(
        self, positions_world: np.ndarray, *, uniform_scale: bool = False,
    ) -> np.ndarray:
        """Bound a postsolve correction without advancing time or writing state.

        Strain and rigid-contact corrections must obey the same conservative
        self-contact bounds as VBD iterations. Reuse Newton's collision query
        and truncation rather than applying an unchecked position write.
        """
        positions = np.asarray(positions_world, dtype=np.float32)
        if positions.shape != (len(self._local_vertices), 3) or not np.isfinite(positions).all():
            raise ValueError("collision-limited correction needs finite source-order positions")
        if not self.solver.particle_enable_self_contact:
            raise ValueError("collision-limited correction requires enabled self contact")
        q = self.state_0.particle_q.numpy()
        displacement = np.zeros_like(q)
        surface = slice(self._surface_start, self._surface_stop)
        displacement[surface] = positions - q[surface]
        displacement[self.model.particle_inv_mass.numpy() <= 0.] = 0.
        if not np.any(displacement):
            return q[surface].copy()
        self.solver._collision_detection_penetration_free(self.state_0)
        self.solver.particle_displacements.assign(displacement)
        self.solver._penetration_free_truncation()
        bounded = self.solver.particle_displacements.numpy()
        if uniform_scale:
            squared = np.einsum('ij,ij->i', displacement, displacement)
            active = squared > 0.
            fractions = np.einsum('ij,ij->i', bounded[active], displacement[active])/squared[active]
            bounded = np.clip(fractions.min(), 0., 1.)*displacement
        return (q + bounded)[surface].copy()

    def set_surface_state_world(self, positions_world: np.ndarray,
                                velocities_world: np.ndarray) -> None:
        """Write a projected surface state before the next Newton substep."""
        positions = np.asarray(positions_world, dtype=np.float32)
        velocities = np.asarray(velocities_world, dtype=np.float32)
        expected = (len(self._local_vertices), 3)
        if (positions.shape != expected or velocities.shape != expected
                or not np.isfinite(positions).all() or not np.isfinite(velocities).all()):
            raise ValueError("projected surface state must be finite and source ordered")
        q = self.state_0.particle_q.numpy()
        qd = self.state_0.particle_qd.numpy()
        q[self._surface_start:self._surface_stop] = positions
        qd[self._surface_start:self._surface_stop] = velocities
        self.state_0.particle_q.assign(q)
        self.state_0.particle_qd.assign(qd)

    def velocities_world(self) -> np.ndarray:
        return np.asarray(
            self.state_0.particle_qd.numpy()[self._surface_start : self._surface_stop],
            dtype=np.float32,
        ).copy()

    def resultant_force_world(self) -> np.ndarray:
        """Return the solved net surface force from the last VBD iteration."""

        forces = np.asarray(
            self.solver.particle_forces.numpy()[
                self._surface_start : self._surface_stop
            ],
            dtype=np.float64,
        )
        return np.sum(forces, axis=0)


__all__ = [
    "BoxColliderSpec",
    "DeformableSurfaceMaterial",
    "SpatialSurfaceMaterial",
    "apply_spatial_surface_material",
    "signed_hinge_angles",
    "MeshColliderSpec",
    "SurfaceAttachmentSpec",
    "NewtonDeformableSurfaceSolver",
]
