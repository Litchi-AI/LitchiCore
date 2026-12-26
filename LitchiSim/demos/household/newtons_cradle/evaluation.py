"""Compare the motion before and after the first free-flight collision."""

import numpy as np

from .motion import RELEASE
from .scene import CORD, X


def evaluate(data, unexpected):
    q = data["qpos"]
    t = data["time"]
    count = int(data["count"])
    hand = data["normal"]
    load = hand.max(0)
    active = np.flatnonzero(hand.max(1) > 0.01)
    last = float(t[active[-1]]) if len(active) else None
    p = q[:, 65:].reshape(-1, 5, 7)[:, :, :3]
    dx = p[:, :, 0] - X
    pass_time = np.flatnonzero((t > RELEASE) & (data["impulse"].max(1) > 0.02))
    onset = float(t[pass_time[0]]) if len(pass_time) else None
    swing = np.max(dx[t < RELEASE + 0.04], axis=0)
    peak = np.zeros(5)
    back = np.zeros(5)
    if onset is not None:
        # Disjoint time windows of the same duration for both input counts.
        peak = -dx[(t >= onset) & (t < onset + 0.33)].min(0)
        back = dx[(t >= onset + 0.36) & (t < onset + 0.75)].max(0)
    cables = data["length"]
    joints = data["maxspeed"]
    integrity = (
        not unexpected
        and np.all(joints <= [2.175] * 4 + [2.61] * 3)
        and data["overlap"] < 0.00009
        and data["penetration"] < 0.0006
        and cables.max() - CORD < 0.00045
        and abs(q[:, 58:60]).max() < 0.0008
    )
    if data["miss"]:
        success = last is None and data["impulse"].max() == 0 and abs(dx).max() < 0.0001
    else:
        success = (
            np.array_equal(np.flatnonzero(load > 0.01), [5 - count])
            and last is not None
            and onset is not None
            and 1.5 < last < onset - 0.08
            and swing[-count:].min() > 0.044
            and swing[:-count].max() < 0.007
            and peak[:count].min() > 0.75 * swing.max()
            and peak[count:].max() < 0.2 * swing.max()
            and back[-count:].min() > 0.64 * swing.max()
            and back[:-count].max() < 0.25 * swing.max()
        )

    def mm(arr):
        return (arr * 1000).round(3).tolist()

    return {
        "success": bool(success and integrity),
        "total_steps": int(data["substeps"]),
        "last_hand_contact_s": last,
        "first_free_impact_s": onset,
        "peak_index_normal_N": load.round(4).tolist(),
        "pull_mm": mm(swing),
        "first_left_excursion_mm": mm(peak),
        "first_right_return_mm": mm(back),
        "max_lateral_drift_mm": mm(abs(p[:, :, 1]).max(0)),
        "max_ball_compression_um": round(float(data["overlap"]) * 1e6, 3),
        "max_hand_overlap_mm": round(float(data["penetration"]) * 1e3, 4),
        "max_cord_stretch_mm": round(float(cables.max() - CORD) * 1e3, 4),
        "max_base_shift_mm": round(float(abs(q[:, 58:60]).max()) * 1e3, 5),
        "joint_speed_rad_s": joints.round(4).tolist(),
        "unexpected_contacts": unexpected,
    }
