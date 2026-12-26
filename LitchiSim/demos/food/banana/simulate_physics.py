"""SI banana peel shell, cohesion and compliant-grip time integration."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import time

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.blender.data import world_vertices
from litchisim.engine.backend.newton_deformable_surface import (
    NewtonDeformableSurfaceSolver, SurfaceAttachmentSpec)

from .boundaries import BananaBoundaries
from .cohesion import CohesiveInterface
from .collision_correction import ContinuousCorrectionGuard, intrinsic_contact_exclusions
from .geometry import BananaPrepared
from .grip import CompliantGrip
from .markers import BananaMarkers
from .markers import map_markers
from .material import (BananaParams, FiberNetwork, fiber_forces,
                       validate_explicit_fiber_stability)
from .layered_material import LayeredPeelProfile
from .physics_mesh import PhysicsMesh
from .shell_model import (align_shape_by_root, build_shell_spatial_material,
                          design_outward_free_shape)
from .strain import EdgeStrainLimiter, TriangleStrainLimiter


@dataclass
class BananaResult:
    frames: np.ndarray
    times_s: np.ndarray
    body_world_m: np.ndarray
    peel_world_m: np.ndarray
    bond_damage: np.ndarray
    front_m: np.ndarray
    broken_area_m2: np.ndarray
    grip_captured: np.ndarray
    thumb_contact: np.ndarray
    thumb_gap_m: np.ndarray
    index_gap_m: np.ndarray
    grip_force_N: np.ndarray
    cohesive_force_N: np.ndarray
    cohesive_work_J: np.ndarray
    min_core_vertex_gap_m: np.ndarray
    max_root_error_m: np.ndarray
    pose_support_N_m: np.ndarray
    events: list[dict]
    provenance: dict
    physics_world_m: np.ndarray | None = None
    shared_patch_gap_m: np.ndarray | None = None

    def validate(self) -> None:
        count = len(self.frames)
        if (self.frames.ndim != 1 or self.times_s.shape != (count,)
                or self.body_world_m.shape != (count, 6935, 3)
                or self.peel_world_m.shape != (count, 1495, 3)
                or (self.physics_world_m is not None and
                    (self.physics_world_m.ndim != 3 or
                     self.physics_world_m.shape[0] != count or
                     self.physics_world_m.shape[2] != 3 or
                     not np.isfinite(self.physics_world_m).all()))
                or (self.shared_patch_gap_m is not None and
                    (self.shared_patch_gap_m.shape != (count,) or
                     not np.isfinite(self.shared_patch_gap_m).all()))
                or self.bond_damage.shape[0] != count
                or any(array.shape[0] != count for array in (
                    self.front_m, self.broken_area_m2, self.grip_captured,
                    self.thumb_contact, self.thumb_gap_m, self.index_gap_m,
                    self.grip_force_N, self.cohesive_force_N, self.cohesive_work_J,
                    self.min_core_vertex_gap_m, self.max_root_error_m,
                    self.pose_support_N_m))
                or not np.isfinite(self.body_world_m).all()
                or not np.isfinite(self.peel_world_m).all()
                or not np.isfinite(self.bond_damage).all()
                or not np.isfinite(self.thumb_gap_m).all()
                or not np.isfinite(self.index_gap_m).all()
                or np.any(np.diff(self.bond_damage, axis=0) < -1e-10)):
            raise ValueError("banana result violates source-order SI or irreversible-damage contract")

    def save(self, output_dir: Path) -> tuple[Path, Path]:
        self.validate()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        arrays = output_dir / "banana_result.npz"
        manifest = output_dir / "banana_result.json"
        if arrays.exists() or manifest.exists():
            raise FileExistsError("banana result is immutable; choose a new run directory")
        np.savez_compressed(arrays, **{key: value for key, value in vars(self).items()
                                       if isinstance(value, np.ndarray)})
        manifest.write_text(json.dumps({"provenance": self.provenance,
                                        "events": self.events,
                                        "arrays": arrays.name,
                                        "units": {"length": "m", "force": "N", "time": "s",
                                                  "work": "J"}}, indent=2), encoding="utf-8")
        return arrays, manifest

    @classmethod
    def load(cls, output_dir: Path) -> "BananaResult":
        output_dir = Path(output_dir)
        metadata = json.loads((output_dir / "banana_result.json").read_text())
        with np.load(output_dir / metadata["arrays"], allow_pickle=False) as file:
            arrays = {key: file[key].copy() for key in file.files}
        result = cls(**arrays, events=metadata["events"], provenance=metadata["provenance"])
        result.validate()
        return result


def _world_mesh(boundaries: BananaBoundaries, alias: str, time_s: float):
    position, quaternion = boundaries.pose_at(alias, time_s)
    return Rotation.from_quat(quaternion).apply(boundaries.meshes[alias][0]) + position


def run_peel(prepared: BananaPrepared, markers: BananaMarkers,
             boundaries: BananaBoundaries, params: BananaParams, *,
             dt: float = 1/240, iterations: int = 12,
             end_frame: int | None = None, progress=None,
             diagnostic=None, self_contact: bool = False,
             self_contact_rest_exclusion_radius_m: float = 0.0,
             soft_contact_stiffness: float | None = None,
             contact_projection_iterations: int = 0,
             deterministic_soft_contacts: bool = False,
             full_surface_contact: bool = False,
             hand_collision_links: str = "all",
             sdf_cache_dir: Path | None = None,
             strain_projection_enabled: bool = True,
             triangle_strain_projection_iterations: int = 0,
             preserve_self_contact_projections: bool = True,
             projection_velocity_gain: float = 1.0,
             preferred_hinges: str = "initial",
             preferred_hinge_weight: float = 1.0,
             outward_bend_deg: float = 90.0,
             physics_mesh: PhysicsMesh | None = None,
             layered_profile: LayeredPeelProfile | None = None,
             full_hand_collision: bool = False,
             overreach_release_enabled: bool = True,
             grip_force_mode: str = "implicit",
             support_intact_shell_pregrasp: bool = False) -> BananaResult:
    """Drive a pre-cut 1495-vertex strip with 24 fps kinematic scene motion.

    ``end_frame`` runs a prefix for contact/stability smoke tests.  The complete
    source timeline is required for Blender replay, including any settling tail.
    """
    prepared.metric_scene.verify_identity()
    if not isinstance(support_intact_shell_pregrasp, bool):
        raise ValueError("intact pregrasp support must be a boolean")
    if not 0.0 <= projection_velocity_gain <= 1.0:
        raise ValueError("projection_velocity_gain must lie in [0, 1]")
    if contact_projection_iterations < 0:
        raise ValueError("contact_projection_iterations must be nonnegative")
    if triangle_strain_projection_iterations < 0:
        raise ValueError("triangle strain projection iterations must be nonnegative")
    if triangle_strain_projection_iterations and physics_mesh is None:
        raise ValueError("triangle strain projection requires a coarse physics mesh")
    if preferred_hinges not in ("initial", "artist", "outward"):
        raise ValueError("preferred_hinges must be 'initial', 'artist', or 'outward'")
    if grip_force_mode not in ("implicit", "explicit"):
        raise ValueError("grip force mode must be 'implicit' or 'explicit'")
    if preferred_hinges != "initial" and physics_mesh is None:
        raise ValueError("noninitial hinge reference requires the layered physics mesh")
    if not np.isfinite(preferred_hinge_weight) or not 0 <= preferred_hinge_weight <= 1:
        raise ValueError("preferred hinge weight must be in [0, 1]")
    if not boundaries.qa.get("contact_ready") or not boundaries.qa.get("grip_kinematics_ready"):
        raise ValueError("reviewed contact and two-finger kinematics must pass before solving")
    frames = np.asarray(prepared.prepared.frames, dtype=np.int32)
    times = np.asarray(prepared.prepared.times, dtype=np.float64)
    if end_frame is not None:
        selected = np.flatnonzero(frames <= end_frame)
        if not len(selected):
            raise ValueError("end_frame precedes the source timeline")
        frames, times = frames[selected], times[selected]
    ratio = (times[1]-times[0])/dt
    ticks_per_frame = int(round(ratio))
    if ticks_per_frame < 1 or abs(ratio-ticks_per_frame) > 1e-6:
        raise ValueError("physics dt must divide one authored 24 fps frame interval")
    source_markers = markers
    source_initial_peel = prepared.prepared.initial_vertices("peel_piece")
    if physics_mesh is not None:
        if (layered_profile is None or
                np.linalg.norm(physics_mesh.render_map.interpolate(
                    physics_mesh.vertices_world_m)-source_initial_peel,
                               axis=1).max() > .0005):
            raise ValueError("layered physics mesh must match the prepared source peel")
        initial_peel = physics_mesh.vertices_world_m
        faces = physics_mesh.faces
    else:
        if layered_profile is not None:
            raise ValueError("a layered profile requires a coarse physics mesh")
        initial_peel = source_initial_peel
        faces = prepared.prepared.meshes["peel_piece"].triangles
    initial_body = prepared.prepared.initial_vertices("body")
    body_faces = prepared.prepared.meshes["body"].triangles
    core_pose0 = boundaries.pose_at("fruit_core", float(times[0]))
    position0, quaternion0 = core_pose0
    rotation0 = Rotation.from_quat(quaternion0)
    peel_local = rotation0.inv().apply(initial_peel-position0)
    source_peel_local = rotation0.inv().apply(source_initial_peel-position0)
    body_local = rotation0.inv().apply(initial_body-position0)
    if physics_mesh is not None:
        core_ids = prepared.body_components[0]
        remap = np.full(len(initial_body), -1, dtype=np.int32)
        remap[core_ids] = np.arange(len(core_ids))
        core_mask = np.all(remap[body_faces] >= 0, axis=1)
        coarse_roles = {
            label: np.flatnonzero(np.isin(physics_mesh.nearest_source_ids,
                                         getattr(source_markers, f"{label}_ids")))
            for label in ("root", "tab", "grip", "bond")}
        markers = map_markers(
            peel_local, faces, body_local[core_ids], remap[body_faces[core_mask]],
            root_ids=coarse_roles["root"], tab_ids=coarse_roles["tab"],
            grip_ids=coarse_roles["grip"], bond_ids=coarse_roles["bond"],
            core_face_original_ids=np.flatnonzero(core_mask))
    root_expected_local = peel_local[markers.root_ids]
    source_root_expected_local = source_peel_local[source_markers.root_ids]
    collider_names = {"fruit_core", "table", "plate"}
    if full_hand_collision:
        if not boundaries.qa.get("full_hand_fit_rms_m"):
            raise ValueError("full hand collision requires fitted official link meshes")
        if hand_collision_links not in ("all", "thumb_index", "active_thumb_index"):
            raise ValueError("unknown hand collision link selection")
        collider_names.update(name for name in boundaries.meshes
                              if name.startswith(("right_", "left_")) and
                              (hand_collision_links != "active_thumb_index" or
                               name.startswith("right_")) and
                              (hand_collision_links == "all" or
                               any(part in name for part in ("thumb", "index", "palm"))))
    world_colliders = [spec for spec in boundaries.collider_specs()
                       if spec.name in collider_names]

    def core_local_pose(position, quaternion, core_position, core_rotation):
        return (core_rotation.inv().apply(np.asarray(position)-core_position),
                (core_rotation.inv()*Rotation.from_quat(quaternion)).as_quat())

    colliders = []
    for spec in world_colliders:
        local_position, local_quaternion = core_local_pose(
            spec.position, spec.quaternion_xyzw, position0, rotation0)
        colliders.append(replace(spec, position=tuple(local_position),
                                 quaternion_xyzw=tuple(local_quaternion),
                                 kinematic=spec.name != "fruit_core"))
    kinematic_collider_names = [spec.name for spec in colliders if spec.kinematic]
    hand_collider_names = {name for name in kinematic_collider_names
                           if name.startswith(("right_", "left_"))}
    if contact_projection_iterations and not hand_collider_names:
        raise ValueError("hand contact projection requires hand colliders")
    world_collider_by_name = {spec.name: spec for spec in world_colliders}
    bond_areas = markers.vertex_areas_m2[markers.bond_ids]
    guide_ids = np.setdiff1d(np.arange(len(initial_peel), dtype=np.int32),
                             np.r_[markers.bond_ids, markers.root_ids])
    grip_guide_offsets = np.searchsorted(guide_ids, markers.grip_ids)
    if not np.array_equal(guide_ids[grip_guide_offsets], markers.grip_ids):
        raise ValueError("grip vertices must be part of the nonbonded free peel")
    attachment_ids = np.r_[markers.bond_ids, guide_ids]
    attachments = SurfaceAttachmentSpec(
        vertex_ids=attachment_ids,
        anchor_positions_local=peel_local[attachment_ids],
        stiffness_N_m=np.r_[params.cohesive_stiffness_Pa_m * bond_areas +
                              (params.pregrasp_pose_support_N_m if support_intact_shell_pregrasp else 0.),
                              np.full(len(guide_ids), params.pregrasp_pose_support_N_m)],
        damping_N_s_m=np.zeros(len(attachment_ids)))
    spatial_material = None
    preferred_shape_qa = None
    if physics_mesh is not None:
        preferred_local = None
        if preferred_hinges == "artist":
            if prepared.reference_peel_world_m is None:
                raise ValueError("artist hinge reference needs source peel animation")
            aligned = align_shape_by_root(
                physics_mesh.render_map.interpolate(initial_peel),
                prepared.reference_peel_world_m[-1], source_markers.root_ids)
            preferred_world = physics_mesh.coarse_to_source_map.interpolate(aligned)
            preferred_local = rotation0.inv().apply(preferred_world-position0)
        elif preferred_hinges == "outward":
            preferred_local, preferred_shape_qa = design_outward_free_shape(
                peel_local, faces, physics_mesh.longitudinal_s,
                markers.root_ids, markers.tab_ids,
                body_local[core_ids].mean(axis=0), bend_deg=outward_bend_deg)
        spatial_material = build_shell_spatial_material(
            peel_local, faces, physics_mesh.longitudinal_s,
            markers.root_ids, markers.tab_ids, layered_profile,
            preferred_vertices_local_m=preferred_local,
            preferred_hinge_weight=preferred_hinge_weight)
    solver = NewtonDeformableSurfaceSolver(
        peel_local, faces, markers.root_ids,
        initial_position=(0., 0., 0.), initial_quaternion_xyzw=(0., 0., 0., 1.),
        colliders=colliders, material=params.newton_material(),
        dt=dt, substeps=1, iterations=iterations, self_contact=self_contact,
        self_contact_rest_exclusion_radius_m=self_contact_rest_exclusion_radius_m,
        soft_contact_stiffness=soft_contact_stiffness,
        deterministic_soft_contacts=deterministic_soft_contacts,
        full_surface_contact=full_surface_contact,
        sdf_cache_dir=sdf_cache_dir,
        attachments=attachments, spatial_material=spatial_material)
    if self_contact and preserve_self_contact_projections:
        if not np.array_equal(solver.model.tri_indices.numpy(), faces):
            raise ValueError("peel contact filters require unchanged Newton triangle IDs")
        vertex_filter, edge_filter = intrinsic_contact_exclusions(
            peel_local, faces, solver.model.edge_indices.numpy()[:, 2:4],
            particle_count=solver.model.particle_count,
            radius_m=self_contact_rest_exclusion_radius_m)
        solver.set_self_contact_exclusion_filters(
            vertex_filter, edge_filter, native_rest_radius_m=0.)
    fiber_axis = peel_local[markers.root_ids].mean(axis=0)-peel_local[markers.tab_ids].mean(axis=0)
    fiber = FiberNetwork.from_rest(peel_local, faces, fiber_axis, params)
    fiber_stability = validate_explicit_fiber_stability(
        fiber, markers.vertex_areas_m2, dt, params)
    strain_limiter = EdgeStrainLimiter(
        peel_local, faces, markers.root_ids,
        max_ratio=params.max_edge_stretch_ratio,
        iterations=params.strain_projection_iterations)
    triangle_limiter = (TriangleStrainLimiter(
        peel_local, faces, markers.root_ids,
        max_ratio=params.max_edge_stretch_ratio,
        iterations=triangle_strain_projection_iterations)
        if triangle_strain_projection_iterations else None)
    projection_guard = (ContinuousCorrectionGuard(
        peel_local, faces, radius_m=self_contact_rest_exclusion_radius_m)
        if self_contact and preserve_self_contact_projections else None)

    def bounded_correction(proposed):
        native_bound = solver.collision_limited_surface_positions_world(
            proposed, uniform_scale=True)
        return projection_guard.limit(solver.vertices_world(), native_bound)
    local_markers = replace(markers, rest_normals=rotation0.inv().apply(markers.rest_normals))
    cohesion = CohesiveInterface(peel_local, faces, body_local, body_faces,
                                 local_markers, params)
    grip = CompliantGrip(markers.grip_ids, len(initial_peel), params)
    result_body = np.empty((len(frames), len(initial_body), 3), dtype=np.float32)
    result_peel = np.empty((len(frames), len(source_initial_peel), 3), dtype=np.float32)
    result_physics = (np.empty((len(frames), len(initial_peel), 3), dtype=np.float32)
                      if physics_mesh is not None else None)
    damage = np.empty((len(frames), len(markers.bond_ids)), dtype=np.float32)
    front = np.zeros(len(frames), dtype=np.float64)
    broken_area = np.zeros(len(frames), dtype=np.float64)
    captured = np.zeros(len(frames), dtype=bool)
    thumb_contact = np.zeros(len(frames), dtype=bool)
    thumb_gap = np.zeros(len(frames), dtype=np.float64)
    index_gap = np.zeros(len(frames), dtype=np.float64)
    shared_patch_gap = np.zeros(len(frames), dtype=np.float64)
    grip_force = np.zeros(len(frames), dtype=np.float64)
    cohesive_force = np.zeros(len(frames), dtype=np.float64)
    work = np.zeros(len(frames), dtype=np.float64)
    min_gap = np.zeros(len(frames), dtype=np.float64)
    root_error = np.zeros(len(frames), dtype=np.float64)
    pose_support = np.zeros(len(frames), dtype=np.float64)
    events = []
    first_contact_time_s = None
    current_pose_support = params.pregrasp_pose_support_N_m
    core_vertex_local = boundaries.meshes["fruit_core"][0]
    from scipy.spatial import cKDTree
    core_tree = cKDTree(core_vertex_local)

    def contact_tab_points(vertices: np.ndarray) -> np.ndarray:
        if physics_mesh is None:
            return vertices[markers.tab_ids]
        return physics_mesh.render_map.deform_points(
            source_peel_local, peel_local, vertices)[source_markers.tab_ids]

    def sample(index: int, bond, grasp):
        frame = int(frames[index])
        time_s = float(times[index])
        pose_position, pose_quaternion = boundaries.pose_at("fruit_core", time_s)
        rotation = Rotation.from_quat(pose_quaternion)
        local_solved = solver.vertices_world()
        if result_physics is not None:
            result_physics[index] = rotation.apply(local_solved) + pose_position
        if physics_mesh is not None:
            local_solved = physics_mesh.render_map.deform_points(
                source_peel_local, peel_local, local_solved)
        result_peel[index] = rotation.apply(local_solved) + pose_position
        if physics_mesh is not None:
            result_peel[index, source_markers.root_ids] = (
                rotation.apply(source_root_expected_local) + pose_position)
        if prepared.reference_body_world_m is not None:
            result_body[index] = prepared.reference_body_world_m[prepared.prepared.frames.index(frame)]
        else:
            result_body[index] = world_vertices(prepared.prepared.meshes["body"],
                                                prepared.prepared.frames.index(frame))
        peel_core_local = rotation.inv().apply(result_peel[index]-pose_position)
        min_gap[index] = float(core_tree.query(peel_core_local)[0].min())
        target_root = rotation.apply(source_root_expected_local) + pose_position
        root_error[index] = float(np.linalg.norm(
            result_peel[index, source_markers.root_ids]-target_root, axis=1).max())
        pose_support[index] = current_pose_support
        damage[index] = bond.damage
        front[index] = bond.front_m
        broken_area[index] = bond.broken_area_m2
        captured[index] = grasp.captured
        thumb_contact[index] = grasp.thumb_active
        thumb_gap[index] = grasp.thumb_gap_m
        index_gap[index] = grasp.index_gap_m
        shared_patch_gap[index] = grasp.shared_patch_gap_m
        grip_force[index] = np.linalg.norm(grasp.reaction_N)
        cohesive_force[index] = np.linalg.norm(bond.reaction_N)
        work[index] = bond.work_J

    # Initial state uses zero displacement; damage stays intact.
    v0 = solver.vertices_world()
    bond = cohesion.step(v0, solver.velocities_world(), body_local,
                         np.eye(3), dt)
    thumb0 = rotation0.inv().apply(
        _world_mesh(boundaries, "right_thumb_tip", float(times[0]))-position0)
    index0 = rotation0.inv().apply(
        _world_mesh(boundaries, "right_index_tip", float(times[0]))-position0)
    palm0 = core_local_pose(*boundaries.pose_at("right_palm", float(times[0])),
                            position0, rotation0)
    grasp = grip.step(v0, solver.velocities_world(), thumb0, index0,
                      *palm0, dt, contact_points_m=contact_tab_points(v0))
    sample(0, bond, grasp)
    started = time.perf_counter()
    max_hand_projection_m = 0.0
    max_hand_penetration_m = 0.0
    realized_grip_reaction_N = 0.0
    realized_grip_vertex_peak_N = 0.0
    for frame_index in range(1, len(frames)):
        for substep in range(1, ticks_per_frame+1):
            now = float(times[frame_index-1] + substep*dt)
            core_position, core_quaternion = boundaries.pose_at("fruit_core", now)
            core_rotation = Rotation.from_quat(core_quaternion)
            for alias in kinematic_collider_names:
                spec = world_collider_by_name[alias]
                world_pose = (boundaries.pose_at(alias, now) if alias in boundaries.tracks
                              else (spec.position, spec.quaternion_xyzw))
                solver.set_collider_pose(alias, *core_local_pose(
                    *world_pose, core_position, core_rotation))
            solver.model.gravity.assign(np.asarray(
                [core_rotation.inv().apply((0., 0., -9.81))], dtype=np.float32))
            vertices = solver.vertices_world()
            velocities = solver.velocities_world()
            bond = cohesion.step(vertices, velocities, body_local, np.eye(3), dt)
            thumb = core_rotation.inv().apply(
                _world_mesh(boundaries, "right_thumb_tip", now)-core_position)
            index = core_rotation.inv().apply(
                _world_mesh(boundaries, "right_index_tip", now)-core_position)
            palm_position, palm_quaternion = boundaries.pose_at("right_palm", now)
            palm_position, palm_quaternion = core_local_pose(
                palm_position, palm_quaternion, core_position, core_rotation)
            grasp = grip.step(vertices, velocities, thumb, index,
                              palm_position, palm_quaternion, dt,
                              contact_points_m=contact_tab_points(vertices))
            reach_limit = params.grip_reach_ratio * cohesion.root_reach_m
            requested_reach = (float(np.linalg.norm(
                (Rotation.from_quat(palm_quaternion).apply(grip.local_offsets) +
                 palm_position).mean(axis=0) -
                vertices[markers.root_ids].mean(axis=0)))
                if grasp.thumb_active else 0.)
            if (overreach_release_enabled and grasp.thumb_active
                    and requested_reach > reach_limit):
                grip.release_for_slip()
                # The source hand continues far beyond the strip's rest
                # length. Losing the frictional pinch dissipates the momentum
                # accumulated while the tab was dragged at the force cap.
                velocities = velocities * params.grip_slip_velocity_retention
                solver.set_surface_state_world(vertices, velocities)
                grasp = replace(grasp, captured=False, thumb_active=False,
                                forces_N=np.zeros_like(vertices),
                                reaction_N=np.zeros(3), event="slip_release")
            if grasp.event in ("thumb_contact", "capture") and first_contact_time_s is None:
                first_contact_time_s = now
            current_pose_support = (params.pregrasp_pose_support_N_m if first_contact_time_s is None
                else params.pregrasp_pose_support_N_m * max(
                    0., 1.-(now-first_contact_time_s)/params.pose_support_release_s))
            guide_anchor = peel_local[guide_ids].copy()
            guide_stiffness = np.full(len(guide_ids), current_pose_support)
            if grasp.thumb_active and grip_force_mode == "implicit":
                active_offsets = np.searchsorted(guide_ids, grip.active_ids)
                if not np.array_equal(guide_ids[active_offsets], grip.active_ids):
                    raise ValueError("active grip patch is outside the free peel")
                # A nearby implicit anchor has the pad force computed by the
                # finite-friction grip at the current state. Only the local
                # contact patch receives that force and its stabilizing tangent.
                pad_stiffness = params.grip_stiffness_N_m * grasp.pinch_strength
                guide_anchor[active_offsets] = (
                    vertices[grip.active_ids] +
                    grasp.forces_N[grip.active_ids]/max(pad_stiffness, 1e-12))
                guide_stiffness[active_offsets] = pad_stiffness
            solver.set_attachment_positions_world(np.vstack(
                (peel_local[markers.bond_ids], guide_anchor)))
            solver.set_attachment_stiffness(np.r_[
                params.cohesive_stiffness_Pa_m * bond_areas * (1.0-bond.damage) +
                (current_pose_support if support_intact_shell_pregrasp else 0.),
                guide_stiffness])
            if grasp.event:
                event = {"time_s": now, "frame_near": int(frames[frame_index]),
                         "event": grasp.event, "thumb_gap_m": grasp.thumb_gap_m,
                         "index_gap_m": grasp.index_gap_m,
                         "shared_patch_gap_m": grasp.shared_patch_gap_m}
                if grasp.event == "slip_release":
                    event["requested_root_tab_reach_m"] = requested_reach
                events.append(event)
            fiber_force = fiber_forces(vertices, velocities, fiber, params)
            forces = (fiber_force + grasp.forces_N if grip_force_mode == "explicit"
                      else fiber_force)
            if diagnostic:
                diagnostic({"frame": int(frames[frame_index]), "tick": substep,
                            "max_position_m": float(np.max(np.linalg.norm(vertices, axis=1))),
                            "max_speed_m_s": float(np.max(np.linalg.norm(velocities, axis=1))),
                            "max_fiber_force_N": float(np.max(np.linalg.norm(fiber_force, axis=1))),
                            "max_bond_force_N": float(np.max(np.linalg.norm(bond.forces_N, axis=1))),
                            "max_grip_force_N": float(np.max(np.linalg.norm(grasp.forces_N, axis=1))),
                            "max_total_force_N": float(np.max(np.linalg.norm(forces, axis=1))),
                            "thumb_gap_m": grasp.thumb_gap_m,
                            "index_gap_m": grasp.index_gap_m,
                            "thumb_active": grasp.thumb_active,
                            "max_damage": float(bond.damage.max())})
            solver.set_vertex_forces(np.arange(len(vertices), dtype=np.int32), forces)
            solver.step()
            if not np.isfinite(solver.vertices_world()).all():
                raise FloatingPointError(f"nonfinite peel state at frame {frames[frame_index]}, tick {substep}")
            solved = solver.vertices_world()
            solved_velocity = solver.velocities_world()
            if strain_projection_enabled or triangle_limiter is not None:
                # Bound small material sweeps independently, updating the live
                # geometry between them so collision limits remain current.
                sweep_size = (10 if projection_guard is not None
                              else max(triangle_strain_projection_iterations, 1))
                sweep_starts = range(0, max(triangle_strain_projection_iterations, 1), sweep_size)
                projected = solved
                for sweep in sweep_starts:
                    current = projected
                    projected = (strain_limiter.project(current)
                                 if strain_projection_enabled and sweep == 0 else current)
                    if triangle_limiter is not None:
                        triangle_limiter.iterations = min(
                            sweep_size, triangle_strain_projection_iterations-sweep)
                        projected = triangle_limiter.project(projected)
                    if projection_guard is not None:
                        projected = bounded_correction(projected)
                        if triangle_limiter is not None:
                            peak = triangle_limiter.singular_values(current)[:, 0].max()
                            # Shared-vertex averaging can increase the worst
                            # triangle. Accept only a nonworsening material step.
                            proposal = projected
                            for backtrack in range(9):
                                trial = current + (proposal-current)*(0.5**backtrack)
                                if triangle_limiter.singular_values(trial)[:, 0].max() <= peak+1e-6:
                                    projected = trial
                                    break
                            else:
                                projected = current
                    correction_velocity = (projected-solved)/dt
                    solver.set_surface_state_world(
                        projected, solved_velocity + projection_velocity_gain*correction_velocity)
            if contact_projection_iterations:
                contact_report = solver.project_kinematic_soft_contacts(
                    hand_collider_names, iterations=contact_projection_iterations,
                    preserve_self_contact=projection_guard is not None,
                    correction_limiter=bounded_correction if projection_guard is not None else None)
                max_hand_projection_m = max(max_hand_projection_m,
                                            float(contact_report["max_displacement_m"]))
                max_hand_penetration_m = max(max_hand_penetration_m,
                                             float(contact_report["max_depth_m"]))
            if grasp.thumb_active and grip_force_mode == "implicit":
                residual = guide_stiffness[active_offsets, None] * (
                    guide_anchor[active_offsets]-solver.vertices_world()[grip.active_ids])
                realized_grip_reaction_N = float(np.linalg.norm(residual.sum(axis=0)))
                realized_grip_vertex_peak_N = float(np.linalg.norm(residual, axis=1).max())
            else:
                realized_grip_reaction_N = 0.0
                realized_grip_vertex_peak_N = 0.0
        sample(frame_index, bond, grasp)
        if progress and (frame_index % 25 == 0 or frame_index == len(frames)-1
                         or 240 <= int(frames[frame_index]) <= 270):
            generated_soft_count = int(solver.contacts.soft_contact_count.numpy()[0])
            soft_count = min(generated_soft_count, solver.contacts.soft_contact_max)
            shape_ids, shape_counts = np.unique(
                solver.contacts.soft_contact_shape.numpy()[:soft_count],
                return_counts=True)
            contact_links = {solver.model.shape_label[int(shape_id)]: int(count)
                             for shape_id, count in zip(shape_ids, shape_counts)
                             if 0 <= shape_id < len(solver.model.shape_label)}
            progress({"frame": int(frames[frame_index]), "elapsed_s": time.perf_counter()-started,
                      "front_m": front[frame_index], "grip": bool(captured[frame_index]),
                      "thumb_contact": bool(thumb_contact[frame_index]),
                      "broken_area_m2": broken_area[frame_index],
                      "max_bond_damage": float(bond.damage.max()),
                      "generated_soft_contact_count": generated_soft_count,
                      "soft_contact_capacity": solver.contacts.soft_contact_max,
                      "max_hand_projection_m": max_hand_projection_m,
                      "max_hand_penetration_m": max_hand_penetration_m,
                      "grip_patch_vertex_count": int(len(grip.active_ids)),
                      "grip_realized_reaction_N": realized_grip_reaction_N,
                      "grip_realized_vertex_peak_N": realized_grip_vertex_peak_N,
                      "soft_contacts_by_collider": contact_links,
                      "max_relative_deformation_m": float(
                          np.linalg.norm(solver.vertices_world()-peel_local,axis=1).max())})
    result = BananaResult(frames, times, result_body, result_peel, damage, front,
                          broken_area, captured, thumb_contact, thumb_gap, index_gap,
                          grip_force, cohesive_force, work,
                          min_gap, root_error, pose_support, events,
                          {"metric_scene_sha256": prepared.metric_scene.metric_sha256,
                           "raw_source_sha256": prepared.metric_scene.raw_sha256,
                           "binding_sha256": prepared.prepared.motion.motion.binding_sha256,
                           "motion_sha256": prepared.prepared.motion.fingerprint,
                           "params": asdict(params), "dt_s": dt,
                           "layered_profile": (asdict(layered_profile)
                                               if layered_profile is not None else None),
                           "physics_mesh": ({"vertex_count": len(initial_peel),
                                             "face_count": len(faces),
                                             "max_render_mapping_error_m": float(
                                                 physics_mesh.render_map.distance_m.max()),
                                             "minimum_double_area_m2": physics_mesh.min_double_area_m2}
                                            if physics_mesh is not None else None),
                           "explicit_fiber_stability": fiber_stability,
                           "edge_strain_limit": {"max_ratio": params.max_edge_stretch_ratio,
                                                "projection_iterations": params.strain_projection_iterations,
                                                "velocity_correction_gain": projection_velocity_gain,
                                                "enabled": strain_projection_enabled},
                           "preferred_hinges": preferred_hinges,
                           "preferred_hinge_weight": preferred_hinge_weight,
                           "preferred_shape_qa": preferred_shape_qa,
                           "soft_contact_stiffness_N_m": soft_contact_stiffness,
                           "hand_contact_projection_iterations": contact_projection_iterations,
                           "deterministic_soft_contacts": deterministic_soft_contacts,
                           "triangle_strain_projection_iterations":
                               triangle_strain_projection_iterations,
                           "cohesion_coupling": "implicit Newton VBD zero-rest attachment springs with damage-controlled stiffness",
                           "front_definition": "maximum tab-geodesic distance of broken bonds connected to the free tab through free or broken vertices",
                           "solver_frame": "fruit-core-local; gravity and colliders transformed per substep",
                           "moving_frame_approximation": "rigid carrier acceleration and Coriolis forces omitted",
                           "pregrasp_pose_boundary": (
                               "all unpinned peel vertices receive intact-skin rest support until first thumb contact, then linearly released"
                               if support_intact_shell_pregrasp else
                               "nonbonded free peel vertices receive a weak rest-shape guide until first thumb contact, then linearly released"),
                           "support_intact_shell_pregrasp": support_intact_shell_pregrasp,
                           "active_newton_colliders": [spec.name for spec in colliders],
                           "full_hand_collision": full_hand_collision,
                           "full_surface_contact": full_surface_contact,
                           "hand_collision_links": hand_collision_links,
                           "peel_self_contact": self_contact,
                           "self_contact_rest_exclusion_radius_m": float(self_contact_rest_exclusion_radius_m),
                           "self_contact_projection_guard": bool(self_contact and preserve_self_contact_projections),
                           "self_contact_rest_filter_rule": (
                               "all incident triangle pairs intrinsic-local; nonmesh anchors excluded"
                               if projection_guard is not None else "native primitive rest distance"),
                           "native_rest_primitive_exclusion_radius_m": float(
                               solver.solver.particle_rest_shape_contact_exclusion_radius),
                           "self_contact_projection_rule": (
                               "uniform native bound and swept triangle separating axes; intrinsic rest neighborhood"
                               if projection_guard is not None else "disabled"),
                           "grip_contact_geometry": "1:1 fingertip meshes must approach the same source-mapped tab patch for two-finger capture; friction-limited pad forces act only on the local patch",
                           "grip_force_mode": grip_force_mode,
                           "grip_release_taper": "smoothstep pad force and tangent stiffness from capture gap to release gap",
                           "physical_pinch_witness": boundaries.qa.get("physical_pinch_witness"),
                           "rest_shape_pinch_witness": boundaries.qa.get("rest_shape_pinch_witness"),
                           "hybrid_physical_pinch_witness": boundaries.qa.get("hybrid_physical_pinch_witness"),
                           "grip_overreach_release": {"root_tab_rest_geodesic_m": cohesion.root_reach_m,
                                                      "enabled": overreach_release_enabled,
                                                      "max_distance_ratio": params.grip_reach_ratio,
                                                      "velocity_retention": params.grip_slip_velocity_retention,
                                                      "rule": ("release pinch irreversibly when the hand requests a root-to-tab distance beyond the strip length budget"
                                                               if overreach_release_enabled else
                                                               "finite pad-force cap and measured fingertip gaps govern release")},
                           "iterations": iterations,
                           "physical_validation": "unverified; target peel measurements unavailable"},
                          physics_world_m=result_physics,
                          shared_patch_gap_m=shared_patch_gap)
    result.validate()
    return result
