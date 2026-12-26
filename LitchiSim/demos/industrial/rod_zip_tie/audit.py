"""Geometry checks for a threaded strap around the five-rod cross-section."""

from __future__ import annotations

import numpy as np


def enclosed_rods(strap, rods):
    """Signed winding in the workpiece's YZ section, closed through the lock.

    Only use this as a bundling check after the tail has entered the lock.
    It is a cross-section check, not a general 3-D linking-number calculation.
    """
    curve = np.asarray(strap, dtype=float)[:, 1:]
    centers = np.array([rod[np.argmin(abs(rod[:, 0])), 1:] for rod in rods])
    relative = curve[:, None, :] - centers[None]
    following = np.roll(relative, -1, axis=0)
    cross = relative[..., 0] * following[..., 1] - relative[..., 1] * following[..., 0]
    dot = np.sum(relative * following, axis=-1)
    return np.rint(np.sum(np.arctan2(cross, dot), axis=0) / (2 * np.pi)).astype(int)


def result_checks(rows, cfg, anchor_error):
    final = rows[-1]
    held = [r for r in rows if r['time_s'] >= cfg['timeline']['feed_lock_end']]
    checks = dict(
        fixed_rod_anchors=anchor_error < 1e-6,
        tail_through_lock=final['tail_progress_m'] >= .014
            and final['tail_radial_m'] <= cfg['zip_tie']['lock_slot_radius'],
        final_loop_encloses_all_rods=final['enclosed_rods'] == cfg['rods']['count'],
        loop_retained_after_threading=bool(held) and all(
            r['enclosed_rods'] == cfg['rods']['count'] for r in held),
        sampled_rod_nonpenetration=min(r['rod_surface_gap_m'] for r in rows) >= -.0005,
    )
    return checks
