"""Numerical and visual acceptance checks for the banana peel run."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .boundaries import BananaBoundaries, mesh_penetration
from .geometry import BananaPrepared
from .markers import BananaMarkers
from .motion_qa import measure_hand_motion, measure_peel_motion
from .physics_mesh import PhysicsMesh
from .simulate_physics import BananaResult
from .strain import TriangleStrainLimiter


@dataclass(frozen=True)
class BananaQA:
    gates: dict[str, bool]
    measurements: dict
    physical_validation: str
    limitations: list[str]

    @property
    def numerical_pass(self) -> bool:
        return all(self.gates.values())

    def save(self, path: Path) -> Path:
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps({"numerical_pass": self.numerical_pass,
                                    "gates": self.gates,
                                    "measurements": self.measurements,
                                    "physical_validation": self.physical_validation,
                                    "limitations": self.limitations}, indent=2), encoding="utf-8")
        return path


def first_pad_approach(result: BananaResult) -> dict | None:
    """Earliest recorded either-pad approach under the existing grip gap.

    Index contact can precede thumb activation. Keep substep grip events as
    well as frame samples so a brief valid contact is not discarded.
    """
    candidates = [item for item in result.events
                  if item['event'] in ('thumb_contact', 'index_contact', 'capture')]
    gap = float(result.provenance['params']['grip_capture_gap_m'])
    samples = np.flatnonzero(np.minimum(result.thumb_gap_m, result.index_gap_m) <= gap)
    if len(samples):
        row = int(samples[0])
        candidates.append(dict(time_s=float(result.times_s[row]),
                               frame_near=int(result.frames[row]),
                               event='pad_approach',
                               pad='thumb' if result.thumb_gap_m[row] <= result.index_gap_m[row]
                               else 'index', gap_threshold_m=gap))
    return min(candidates, key=lambda item: item['time_s']) if candidates else None


def _broken_components(ids: np.ndarray, damage: np.ndarray,
                       faces: np.ndarray, areas: np.ndarray) -> list[float]:
    broken = set(np.asarray(ids)[np.asarray(damage) >= 1-1e-8].tolist())
    if not broken:
        return []
    adjacency = {int(i): set() for i in broken}
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            if u in broken and v in broken:
                adjacency[int(u)].add(int(v))
                adjacency[int(v)].add(int(u))
    components = []
    while adjacency:
        seed = next(iter(adjacency))
        stack, seen = [seed], set()
        while stack:
            item = stack.pop()
            if item not in seen:
                seen.add(item)
                stack.extend(adjacency[item]-seen)
        components.append(float(areas[list(seen)].sum()))
        for item in seen:
            del adjacency[item]
    return sorted(components, reverse=True)


def evaluate_run(result: BananaResult, prepared: BananaPrepared,
                 markers: BananaMarkers, boundaries: BananaBoundaries,
                 measurements: dict | None = None,
                 physics_mesh: PhysicsMesh | None = None,
                 hand_contact_audit: dict | None = None) -> BananaQA:
    result.validate()
    frames = np.asarray(prepared.prepared.frames)
    if physics_mesh is None:
        bond_ids = markers.bond_ids
        bond_faces = prepared.prepared.meshes['peel_piece'].triangles
        bond_vertex_areas = markers.vertex_areas_m2
    else:
        bond_faces = physics_mesh.faces
        bond_ids = np.flatnonzero(np.isin(physics_mesh.nearest_source_ids,
                                         markers.bond_ids))
        tri = physics_mesh.vertices_world_m[bond_faces]
        face_areas = .5*np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0],
                                                tri[:, 2]-tri[:, 0]), axis=1)
        bond_vertex_areas = np.zeros(len(physics_mesh.vertices_world_m))
        np.add.at(bond_vertex_areas, bond_faces.ravel(), np.repeat(face_areas/3, 3))
        if len(bond_ids) != result.bond_damage.shape[1]:
            raise ValueError('coarse bond IDs and simulated damage order differ')
    area = float(bond_vertex_areas[bond_ids].sum())
    first_capture = next((item for item in result.events if item['event'] == 'capture'), None)
    first_touch = first_pad_approach(result)
    capture_index = (int(np.searchsorted(result.times_s, first_capture['time_s']))
                     if first_capture else len(result.frames)-1)
    precontact_index = (max(0, int(np.searchsorted(result.times_s, first_touch['time_s'])) - 1)
                        if first_touch else len(result.frames)-1)
    prior_broken = float(result.broken_area_m2[:precontact_index+1].max())
    after_broken = float(result.broken_area_m2[-1]-result.broken_area_m2[capture_index])
    peel_faces = prepared.prepared.meshes['peel_piece'].triangles
    triangle = result.peel_world_m[:, peel_faces]
    area_per_face = .5*np.linalg.norm(np.cross(triangle[:, :, 1]-triangle[:, :, 0],
                                               triangle[:, :, 2]-triangle[:, :, 0]), axis=2)
    min_triangle_area = float(area_per_face.min())
    edges = np.unique(np.sort(np.concatenate(
        (peel_faces[:, [0, 1]], peel_faces[:, [1, 2]], peel_faces[:, [2, 0]])), axis=1), axis=0)
    rest = prepared.prepared.initial_vertices('peel_piece')
    rest_lengths = np.linalg.norm(rest[edges[:, 1]]-rest[edges[:, 0]], axis=1)
    edge_ratio = (np.linalg.norm(result.peel_world_m[:, edges[:, 1]]-
                                 result.peel_world_m[:, edges[:, 0]], axis=2) /
                  rest_lengths[None, :])
    peak_p99_edge_ratio = float(np.percentile(edge_ratio, 99, axis=1).max())
    peak_edge_ratio = float(edge_ratio.max())
    principal_peak = principal_p99_peak = None
    if physics_mesh is not None and result.physics_world_m is not None:
        principal_limiter = TriangleStrainLimiter(
            physics_mesh.vertices_world_m, physics_mesh.faces,
            np.array([], dtype=np.int32))
        principal = np.asarray([
            principal_limiter.singular_values(vertices)[:, 0]
            for vertices in result.physics_world_m])
        principal_peak = float(principal.max())
        principal_p99_peak = float(np.percentile(principal, 99, axis=1).max())
    connected = _broken_components(bond_ids, result.bond_damage[-1],
                                   bond_faces, bond_vertex_areas)
    orphan_fraction = (sum(connected[1:])/area) if connected else 0.0
    body_faces = prepared.prepared.meshes['body'].triangles
    ids = prepared.body_components[0]
    source_bonds = markers.bond_ids
    initial_clearance = cKDTree(result.body_world_m[0, ids]).query(
        result.peel_world_m[0, source_bonds])[0]
    final_clearance = cKDTree(result.body_world_m[-1, ids]).query(
        result.peel_world_m[-1, source_bonds])[0]
    bond_clearance_gain = final_clearance-initial_clearance
    # A connected crack alone can leave the broad shell wrapped around fruit.
    # These two extent thresholds describe the intended visible demo result.
    cleared_bond_fraction = float(np.mean(bond_clearance_gain >= .005))
    remap = np.full(6935, -1, dtype=np.int32)
    remap[ids] = np.arange(len(ids))
    core_faces = remap[body_faces]
    core_faces = core_faces[np.all(core_faces >= 0, axis=1)]
    penetration = {}
    for frame in dict.fromkeys((0, 150, 230, 250, 300, 354, int(result.frames[-1]))):
        index = int(np.flatnonzero(result.frames == frame)[0])
        measurement = mesh_penetration(result.peel_world_m[index],
                                       result.body_world_m[index, ids], core_faces)
        penetration[str(frame)] = measurement
    max_penetration = max(item['max_penetration_m'] for item in penetration.values())
    tip_error = max(value for name, samples in boundaries.qa['overlay_max_error_m'].items()
                    if name.endswith('_tip') for value in samples.values())
    force_cap = result.provenance['params']['grip_force_cap_N']
    # Measure deformation in the moving fruit frame, so authored arm motion
    # cannot hide or exaggerate spontaneous peel motion.
    tab_world = result.peel_world_m[:, markers.tab_ids].mean(axis=1)
    tab_local = np.empty_like(tab_world, dtype=np.float64)
    for index, time_s in enumerate(result.times_s):
        position, quaternion = boundaries.pose_at('fruit_core', float(time_s))
        tab_local[index] = Rotation.from_quat(quaternion).inv().apply(
            tab_world[index]-position)
    tab_speed = np.linalg.norm(np.diff(tab_local, axis=0), axis=1) / np.diff(result.times_s)
    before_touch = result.times_s[:-1] < (first_touch['time_s']-.2 if first_touch else result.times_s[-1])
    precontact_speed = float(tab_speed[before_touch].mean()) if before_touch.any() else float('inf')
    precontact_drift = float(np.linalg.norm(
        tab_local[np.flatnonzero(before_touch)[-1]]-tab_local[0])) if before_touch.any() else float('inf')
    release = next((item for item in result.events
                    if item['event'] in ('release', 'slip_release')
                    and (first_capture is None or item['time_s'] > first_capture['time_s'])), None)
    late_window = (result.times_s[:-1] >= max(
        float(result.times_s[0]), float(result.times_s[-1])-1.25))
    late_release_speed = float(tab_speed[late_window].mean()) if release and late_window.any() else 0.0
    motion = measure_peel_motion(result, peel_faces, markers.root_ids, markers.tab_ids)
    hand_motion = measure_hand_motion(boundaries, result.times_s[result.frames >= 180])
    # These are visual settling thresholds for this 24 fps demo, not measured
    # banana material properties. Keep them independent of the tested run.
    gates = {
        'complete_source_order_frames': np.array_equal(result.frames, frames),
        'finite_state': bool(np.isfinite(result.peel_world_m).all()),
        'rendered_hand_rotation_step_le_8deg': hand_motion['max_step_rotation_deg'] <= 8.,
        'permanent_root_error_le_1um': bool(np.max(result.max_root_error_m) <= 1e-6),
        'no_healing': bool(np.all(np.diff(result.bond_damage, axis=0) >= -1e-8)),
        'pregrasp_broken_area_le_1pct': prior_broken/area <= .01,
        'two_finger_capture': first_capture is not None,
        'pull_advances_damage': after_broken/area >= .05,
        'connected_front_ge_60mm': float(result.front_m[-1]) >= .060,
        'late_bond_clearance_gain_5mm_ge_30pct': cleared_bond_fraction >= .30,
        'nondecreasing_fracture_work': bool(np.all(np.diff(result.cohesive_work_J) >= -1e-9)),
        'nondegenerate_triangles': min_triangle_area > 1e-10,
        'peak_p99_edge_stretch_le_1p5': peak_p99_edge_ratio <= 1.5,
        'peak_edge_stretch_le_2': peak_edge_ratio <= 2.0,
        'single_main_front': orphan_fraction <= .02,
        'selected_core_penetration_le_1mm': max_penetration <= .001,
        'tip_overlay_le_2mm': tip_error <= .002,
        'grip_force_below_cap': float(result.grip_force_N.max()) <= force_cap + 1e-5,
        'precontact_tab_mean_speed_le_5mm_s': precontact_speed <= .005,
        'precontact_tab_drift_le_3mm': precontact_drift <= .003,
        'late_release_tab_mean_speed_le_50mm_s': late_release_speed <= .05,
        'postcapture_release_event': release is not None,
        'late_shell_large_face_area_coverage_ge_75pct':
            motion['late_face_rest_area_coverage_fraction'] >= .75,
        'late_shell_normal_p50_le_30deg_s':
            motion['late_large_face_normal_speed_p50_deg_s'] <= 30.,
        'late_shell_normal_p95_le_120deg_s':
            motion['late_large_face_normal_speed_p95_deg_s'] <= 120.,
        'late_section_mean_rotation_le_45deg_s':
            max(motion['late_section_mean_angular_speed_deg_s'].values()) <= 45.,
        'late_relative_twist_range_le_20deg':
            motion['late_relative_twist_range_deg'] <= 20.,
        'late_relative_twist_travel_le_40deg':
            motion['late_relative_twist_travel_deg'] <= 40.,
    }
    if physics_mesh is not None:
        gates['peak_p99_principal_stretch_le_1p5'] = (
            principal_p99_peak is not None and principal_p99_peak <= 1.5)
        gates['peak_principal_stretch_le_2'] = (
            principal_peak is not None and principal_peak <= 2.)
        gates['no_precontact_bond_damage'] = bool(
            np.max(result.bond_damage[:precontact_index+1]) <= 1e-6)
        # One settling half turn is allowed when gravity drops the released tab.
        # The final-window range and travel gates catch continued spinning.
        gates['postrelease_twist_travel_le_180deg'] = (
            motion['postrelease_relative_twist_travel_deg'] <= 180.)
        gates['late_section_shape_change_le_2mm'] = (
            max(motion['late_section_shape_change_max_m'].values()) <= .002)
    if result.shared_patch_gap_m is not None:
        gates['same_patch_capture'] = bool(
            first_capture is not None and
            first_capture.get('shared_patch_gap_m', float('inf')) <=
            result.provenance['params']['grip_capture_gap_m'])
    if hand_contact_audit is not None:
        missing = set(map(str, result.frames)) - set(hand_contact_audit)
        if missing:
            raise ValueError(f'hand contact audit omits {len(missing)} result frames')
        crossings = [int(hand_contact_audit[str(frame)]['intersecting_peel_faces'])
                     for frame in result.frames]
        pinned_crossings = [int(hand_contact_audit[str(frame)]['pinned_root_faces'])
                            for frame in result.frames]
        raw_self_crossings = [int(hand_contact_audit[str(frame)].get(
            'nonadjacent_self_intersection_pairs', 0)) for frame in result.frames]
        self_crossings = [int(hand_contact_audit[str(frame)].get(
            'nonlocal_self_intersection_pairs', raw_self_crossings[index]))
            for index, frame in enumerate(result.frames)]
        gates['all_frame_hand_surface_no_crossing'] = max(crossings) == 0
        gates['all_frame_peel_nonlocal_self_no_crossing'] = max(self_crossings) == 0
    values = {
        'bond_area_m2': area,
        'pregrasp_broken_area_fraction': prior_broken/area,
        'final_connected_front_m': float(result.front_m[-1]),
        'late_bond_clearance_gain_5mm_fraction': cleared_bond_fraction,
        'postcapture_broken_area_fraction': after_broken/area,
        'capture_event': first_capture,
        'first_thumb_contact_event': next((item for item in result.events
                                         if item['event'] == 'thumb_contact'), None),
        'first_pad_approach': first_touch,
        'pad_approach_gap_threshold_m': float(result.provenance['params']['grip_capture_gap_m']),
        'final_broken_components_area_m2': connected,
        'orphan_broken_area_fraction': orphan_fraction,
        'min_triangle_area_m2': min_triangle_area,
        'peak_p99_edge_stretch_ratio': peak_p99_edge_ratio,
        'peak_edge_stretch_ratio': peak_edge_ratio,
        'peak_principal_stretch_ratio': principal_peak,
        'peak_p99_principal_stretch_ratio': principal_p99_peak,
        'max_root_error_m': float(np.max(result.max_root_error_m)),
        'max_grip_force_N': float(np.max(result.grip_force_N)),
        'minimum_shared_patch_gap_m': (float(result.shared_patch_gap_m.min())
                                       if result.shared_patch_gap_m is not None else None),
        'peak_cohesive_reaction_N': float(np.max(result.cohesive_force_N)),
        'total_cohesive_work_J': float(result.cohesive_work_J[-1]),
        'selected_core_penetration': penetration,
        'max_selected_core_penetration_m': max_penetration,
        'max_tip_overlay_error_m': tip_error,
        'precontact_tab_mean_speed_m_s': precontact_speed,
        'precontact_tab_drift_m': precontact_drift,
        'late_release_tab_mean_speed_m_s': late_release_speed,
        'peel_motion': motion,
        'hand_motion': hand_motion,
    }
    if hand_contact_audit is not None:
        values['hand_contact_audit'] = {
            'maximum_intersecting_peel_faces': max(crossings),
            'maximum_pinned_root_faces': max(pinned_crossings),
            'frames_with_crossing': int(np.count_nonzero(crossings)),
            'maximum_nonadjacent_self_intersection_pairs': max(raw_self_crossings),
            'frames_with_raw_self_crossing': int(np.count_nonzero(raw_self_crossings)),
            'maximum_nonlocal_self_intersection_pairs': max(self_crossings),
            'frames_with_self_crossing': int(np.count_nonzero(self_crossings))}
    physical = 'unverified' if measurements is None else 'measurements supplied; compare held-out force and front trajectories separately'
    limitations = [
        'Core penetration is checked at selected rendered frames; solver-tick tunneling requires a separate dense query.',
        'Peel thickness, mass, elastic response, fracture energy and friction are provisional until measured on the target banana.',
        'The edge and triangle strain projections are approximate; the recorded edge and principal stretch ratios quantify their remaining error.',
        'Section twist comes from best-fit band rotations; inspect the recorded rest-shape fit residual before treating the angle as a material measurement. Late shape change is measured relative to the first settled frame.',
    ]
    if any(item['event'] == 'slip_release' for item in result.events):
        limitations.append('The authored hand motion exceeds the peel root-to-tab rest length; a one-way grip slip releases the tab.')
    return BananaQA(gates, values, physical, limitations)
