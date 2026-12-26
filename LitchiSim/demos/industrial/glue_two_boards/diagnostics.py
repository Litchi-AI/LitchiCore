"""Geometric wet-joint checks, independent of particle surface reconstruction."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def joint_volume_metrics(positions, board_pose, scene, spacing, *, film_volume=0.0, source_volume=None,
                         edge_volume=None):
    """Compare reference particle volume with the actual tilted overlap void.

    Particle counts measure reference volume, not occupied volume: reporting
    both exposes numerical overpacking that a penetration check can miss.
    Side squeeze-out excludes drips below the seam and material past the ends.
    """
    p = np.asarray(positions, float)
    b = np.asarray(board_pose, float)
    a = scene["board_a"]
    c = np.asarray(a["center"], float)
    ha = np.asarray(a["size"], float) / 2
    hb = np.asarray(scene["board_b"]["size"], float) / 2
    rotation = Rotation.from_quat(b[3:])
    normal = rotation.as_matrix()[:, 2]
    if normal[2] < 0.9:
        raise ValueError("joint volume requires the upper board to remain upright")
    top = c[2] + ha[2]

    def lower_face(x, y):
        return b[2] + (-hb[2] - (x - b[0]) * normal[0]
                       - (y - b[1]) * normal[1]) / normal[2]

    # Midpoint quadrature over A's entire top edge, clipped to B's footprint.
    nx = max(1, int(np.ceil(2 * ha[0] / 0.0001)))
    ny = max(1, int(np.ceil(2 * ha[1] / 0.0005)))
    dx, dy = 2 * ha[0] / nx, 2 * ha[1] / ny
    x, y = np.meshgrid(c[0] - ha[0] + (np.arange(nx) + 0.5) * dx,
                       c[1] - ha[1] + (np.arange(ny) + 0.5) * dy)
    z = lower_face(x, y)
    local = rotation.inv().apply(np.c_[x.ravel(), y.ravel(), z.ravel()] - b[:3])
    overlap = np.all(np.abs(local[:, :2]) <= hb[:2], axis=1)
    gap = z.ravel()[overlap] - top
    void_ml = float(np.maximum(gap, 0).sum() * dx * dy * 1e6)
    dv = spacing ** 3 * 1e6
    lp = rotation.inv().apply(p - b[:3])
    footprint = (np.all(np.abs(p[:, :2] - c[:2]) <= ha[:2], axis=1)
                 & np.all(np.abs(lp[:, :2]) <= hb[:2], axis=1))
    in_gap = footprint & (p[:, 2] >= top - 1e-6) & (lp[:, 2] <= -hb[2] + 1e-6)
    inside_a = np.all(np.abs(p - c) < ha - 0.00005, axis=1)
    inside_b = np.all(np.abs(lp) < hb - 0.00005, axis=1)
    interior = inside_a | inside_b
    near = ((np.abs(p[:, 2] - top) < 0.006) & (np.abs(p[:, 1] - c[1]) < ha[1])
            & ~interior)
    front = near & (p[:, 0] > c[0] + ha[0])
    back = near & (p[:, 0] < c[0] - ha[0])
    bins = np.linspace(c[1] - ha[1], c[1] + ha[1], 31)
    side_bins = np.array([np.histogram(p[mask, 1], bins)[0]*dv for mask in (front, back)])
    edge_ml = 0.
    if edge_volume is not None:
        edge_ml = edge_volume.sum()*1e6
        centres = c[1] - ha[1] + (np.arange(len(edge_volume))+.5)*(2*ha[1]/len(edge_volume))
        for face, side in enumerate((1, 0)):
            side_bins[face] += np.histogram(centres, bins, weights=edge_volume[:, side]*1e6)[0]
    front_ml, back_ml = map(float, side_bins.sum(axis=1))
    coverage = (side_bins >= 0.001).mean(axis=1).tolist()
    total_ml = len(p)*dv + film_volume*1e6 + edge_ml if source_volume is None else source_volume*1e6
    excess_ml = max(total_ml - void_ml, 0.0)
    reference_ml = float(in_gap.sum()*dv + film_volume*1e6)
    return dict(joint_void_ml=void_ml, joint_reference_volume_ml=reference_ml,
                joint_gap_p95_mm=float(np.percentile(gap, 95) * 1000) if len(gap) else None,
                joint_gap_max_mm=float(gap.max() * 1000) if len(gap) else None,
                excess_volume_ml=excess_ml, side_front_ml=front_ml, side_back_ml=back_ml,
                side_excess_fraction=(front_ml + back_ml) / excess_ml if excess_ml else 0.0,
                side_balance_fraction=min(front_ml, back_ml) / max(front_ml + back_ml, 1e-12),
                side_coverage_fraction=coverage,
                wood_intrusion_over_50um_ml=float(interior.sum() * dv),
                joint_overpacking_ratio=reference_ml / max(void_ml, 1e-12))
