"""Root-relative peel rotation and twist measurements for saved SI trajectories."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation

from .simulate_physics import BananaResult


def measure_hand_motion(boundaries, times_s: np.ndarray) -> dict:
    """Measure evaluated hand-link steps, including equivalent quaternion signs.

    This complements peel settling: a smooth shell does not prove that its
    kinematic hands are continuous. Values describe the sampled interval, so
    Blender subframe checks remain necessary for constraint discontinuities.
    """
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('hand motion needs at least two increasing finite sample times')
    measurements = {}
    for name in boundaries.tracks:
        if not name.startswith(('right_', 'left_')):
            continue
        positions, quaternions = zip(*(boundaries.pose_at(name, float(t)) for t in times))
        rotations = Rotation.from_quat(quaternions)
        angles = np.rad2deg((rotations[:-1].inv() * rotations[1:]).magnitude())
        distance = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        measurements[name] = {
            'max_step_rotation_deg': float(angles.max()),
            'max_translation_speed_m_s': float((distance / np.diff(times)).max()),
            'rotation_peak_time_s': float(times[int(angles.argmax()) + 1]),
        }
    if not measurements:
        raise ValueError('hand motion requires right or left hand pose tracks')
    return {'sample_count': len(times), 'links': measurements,
            'max_step_rotation_deg': max(v['max_step_rotation_deg'] for v in measurements.values())}


def _fit_rotation(reference: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the best proper column rotation and its RMS nonrigid residual."""
    ref = reference - reference.mean(axis=0)
    cur = current - current.mean(axis=0)
    u, _, vt = np.linalg.svd(ref.T @ cur)
    row = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    error = np.sqrt(np.mean(np.sum((ref @ row-cur)**2, axis=1)))
    return row.T, float(error)


def _weighted_percentile(values: np.ndarray, weights: np.ndarray, percentile: float) -> float:
    order = np.argsort(values)
    sorted_weights = weights[order]
    index = np.searchsorted(np.cumsum(sorted_weights), percentile / 100 * sorted_weights.sum())
    return float(values[order[min(index, len(order)-1)]])


def _section_shape_change(aligned: np.ndarray, ids: np.ndarray,
                          late_indices: np.ndarray) -> float:
    """Largest nonrigid change from the first settled frame, after rigid fit."""
    reference = aligned[late_indices[0], ids]
    return max(_fit_rotation(reference, aligned[index, ids])[1]
               for index in late_indices)


def _section_ids(rest: np.ndarray, faces: np.ndarray, roots: np.ndarray,
                 tabs: np.ndarray) -> dict[str, np.ndarray]:
    edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                              faces[:, [2, 0]])), axis=1), axis=0)
    lengths = np.linalg.norm(rest[edges[:, 1]]-rest[edges[:, 0]], axis=1)
    graph = coo_matrix((np.r_[lengths, lengths],
                        (np.r_[edges[:, 0], edges[:, 1]],
                         np.r_[edges[:, 1], edges[:, 0]])),
                       shape=(len(rest), len(rest))).tocsr()
    distance = dijkstra(graph, directed=False, indices=roots, min_only=True)
    reach = float(np.median(distance[tabs]))
    if not np.isfinite(reach) or reach <= 0:
        raise ValueError("root and tab must have finite positive geodesic distance")
    sections = {str(fraction): np.flatnonzero(np.abs(distance/reach-fraction) < .1)
                for fraction in (.2, .4, .6, .8)}
    if min(map(len, sections.values())) < 20:
        raise ValueError("peel sections need at least 20 vertices for orientation fitting")
    return sections


def measure_peel_motion(result: BananaResult, faces: np.ndarray,
                        root_ids: np.ndarray, tab_ids: np.ndarray) -> dict:
    """Measure final settling with the authored fruit motion removed.

    Triangle normals are the primary local-rotation measurement. Only faces
    larger than 1 mm² in the rest mesh and with 0.5-2 times rest area are used;
    area coverage is reported so excluded or collapsed faces cannot hide.
    Section rotation and relative twist are a secondary, approximate fit: the
    RMS residual reports how nonrigid each fitted band is.
    """
    xyz = np.asarray(result.peel_world_m, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    roots = np.asarray(root_ids, dtype=np.int32)
    tabs = np.asarray(tab_ids, dtype=np.int32)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("peel motion requires source-order vertices and triangle faces")
    rest = xyz[0]
    aligned = np.empty_like(xyz)
    root_reference = rest[roots]
    root_center = root_reference.mean(axis=0)
    for index, vertices in enumerate(xyz):
        rotation, _ = _fit_rotation(root_reference, vertices[roots])
        aligned[index] = ((vertices-vertices[roots].mean(axis=0))
                          @ rotation + root_center)

    triangle = aligned[:, faces]
    cross = np.cross(triangle[:, :, 1]-triangle[:, :, 0],
                     triangle[:, :, 2]-triangle[:, :, 0])
    double_area = np.linalg.norm(cross, axis=2)
    if np.any(double_area[0] <= 0):
        raise ValueError("peel rest mesh contains a degenerate triangle")
    normal = cross / np.maximum(double_area[:, :, None], 1e-12)
    dot = np.einsum('tfi,tfi->tf', normal[:-1], normal[1:])
    normal_speed = (np.rad2deg(np.arccos(np.clip(dot, -1., 1.))) /
                    np.diff(result.times_s)[:, None])
    rest_area = double_area[0] / 2
    large_face = rest_area >= 1e-6
    ratio = double_area / double_area[0]
    valid = (large_face[None, :] & (ratio[:-1] >= .5) & (ratio[1:] >= .5)
             & (ratio[:-1] <= 2.) & (ratio[1:] <= 2.))
    late_start = float(result.times_s[-1]-1.25)
    late = result.times_s[:-1] >= late_start
    if not late.any():
        raise ValueError("peel motion needs a final 1.25 s settling window")
    chosen = valid[late]
    weights = np.broadcast_to(rest_area, chosen.shape)[chosen]
    values = normal_speed[late][chosen]
    if not len(values):
        raise ValueError("no nondegenerate large faces in the settling window")
    coverage = float(weights.sum()/(late.sum()*rest_area.sum()))

    sections = _section_ids(rest, faces, roots, tabs)
    fitted = {}
    residuals = {}
    for name, ids in sections.items():
        rotations, errors = zip(*(_fit_rotation(rest[ids], frame[ids])
                                  for frame in aligned))
        fitted[name] = Rotation.from_matrix(np.stack(rotations))
        residuals[name] = np.asarray(errors)
    base = fitted['0.2']
    tip = fitted['0.8']
    relative = base.inv() * tip
    center_base = rest[sections['0.2']].mean(axis=0)
    center_tip = rest[sections['0.8']].mean(axis=0)
    axis = center_tip-center_base
    axis /= np.linalg.norm(axis)
    increments = (relative[:-1].inv() * relative[1:]).as_rotvec() @ axis
    twist = np.rad2deg(np.cumsum(np.r_[0., increments]))
    late_indices = np.flatnonzero(result.times_s >= late_start)
    section_speed = {}
    section_residual = {}
    section_shape_change = {}
    for name, sequence in fitted.items():
        speed = np.rad2deg((sequence[:-1].inv()*sequence[1:]).magnitude()
                           / np.diff(result.times_s))
        section_speed[name] = float(speed[late].mean())
        section_residual[name] = float(residuals[name][late_indices].mean())
        section_shape_change[name] = _section_shape_change(aligned, sections[name],
                                                           late_indices)
    capture = next((event for event in result.events if event['event'] == 'capture'), None)
    release = next((event for event in result.events
                    if event['event'] in ('release', 'slip_release')
                    and capture is not None and event['time_s'] > capture['time_s']), None)
    release_index = (int(np.searchsorted(result.times_s, release['time_s']))
                     if release is not None else len(twist)-1)
    return {
        'postcapture_release_event': release,
        'late_window_s': 1.25,
        'late_face_rest_area_coverage_fraction': coverage,
        'late_large_face_normal_speed_p50_deg_s': _weighted_percentile(values, weights, 50),
        'late_large_face_normal_speed_p95_deg_s': _weighted_percentile(values, weights, 95),
        'late_large_face_area_fraction_gt_180deg_s': float(weights[values > 180].sum()/weights.sum()),
        'late_section_mean_angular_speed_deg_s': section_speed,
        'late_section_fit_rms_residual_m': section_residual,
        'late_section_shape_change_max_m': section_shape_change,
        'late_relative_twist_range_deg': float(np.ptp(twist[late_indices])),
        'late_relative_twist_travel_deg': float(np.abs(np.diff(twist[late_indices])).sum()),
        'postrelease_relative_twist_travel_deg': float(np.abs(np.diff(twist[release_index:])).sum()),
        'postrelease_relative_twist_net_deg': float(twist[-1]-twist[release_index]),
        'twist_fit_caution': 'section twist is approximate when band fit residuals are large',
    }
