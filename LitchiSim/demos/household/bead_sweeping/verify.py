"""Verify load paths, free poses and the result in the moving pan frame."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .scene import DEPTH, RAMP, START, WIDTH, N
from .simulate import (
    BEAD,
    HEAD,
    LEFT,
    LEFT_THUMB,
    LIP,
    PAN,
    RIGHT,
    RIGHT_THUMB,
    TABLE,
    TUFT,
)


def evaluate(record):
    q = record["qpos"]
    pan = q[:, 58:65]
    brush = q[:, 65:72]
    tufts = q[:, 72:START:2]
    beads = q[:, START:].reshape(len(q), N, 7)
    load = record["loads"]
    support = record["bed"]
    axis = Rotation.from_quat(pan[:, 3:], scalar_first=True).as_matrix()
    local = ((beads[:, :, :3] - pan[:, None, :3]) @ axis) * 1000
    x, y, z = local.transpose(2, 0, 1)
    within = (
        (x < -RAMP) & (x > -DEPTH + 2.6) & (abs(y) < WIDTH - 2.4) & (z > 3) & (z < 20)
    )
    final = slice(-25, None)
    held = np.all(within[614:], axis=0)
    supported = support[final].mean(axis=0) > 0.0002
    drift = np.linalg.norm(local[final] - local[-1], axis=2).max(axis=0)
    settled = held & supported & (drift < 1)
    bottom = np.array([[a, b, 0] for a in [-DEPTH, 0] for b in [-WIDTH, WIDTH]])
    height = pan[:, 2] * 1000 + (axis[:, 2] @ bottom.T).min(axis=1)
    left = np.minimum(load[:, LEFT_THUMB, PAN], load[:, LEFT, PAN])
    right = np.minimum(load[:, RIGHT_THUMB, HEAD], load[:, RIGHT, HEAD])
    pressure = load[:, TABLE, TUFT]
    carried = load[final, TABLE, PAN] + load[final, TABLE, LIP]
    first = int(within[350].sum())
    second = int(within[600].sum())
    retained = int(settled.sum())
    peaks = [load[s, TUFT, BEAD].max() for s in (slice(160, 315), slice(410, 560))]
    checks = {
        "free_start": np.array_equal(record["initial"], q[0, START:])
        and not within[0].any(),
        "both_grasps": left[95:].min() > 0.1 and right[96:685].min() > 0.1,
        "picked_up": brush[120, 2] > 0.013 and pressure[120] < 0.01,
        "two_strokes": min(peaks) > 0.001
        and 0 < first < second
        and load[:, BEAD, LIP].max() > 0.001,
        "only_tools_touch_beads": load[:, LEFT_THUMB:PAN, BEAD].max() == 0
        and load[:, HEAD, BEAD].max() == 0,
        "elastic_return": np.abs(tufts[160:315]).max() > 0.0002
        and np.abs(tufts[365:390]).max() < 0.00025,
        "brush_released": pressure[final].mean() > 0.5
        and load[final, :, HEAD].max() < 0.001
        and abs(brush[-1, 2]) < 0.001,
        "lifted": height[final].min() > 50 and carried.max() < 0.001,
        "retained": retained == N,
        "contact_bounds": float(record["peak"]) < 0.0007
        and float(record["arm_speed"]) < 2.5,
    }
    return {
        "success": all(checks.values()),
        "checks": {k: bool(v) for k, v in checks.items()},
        "beads": N,
        "first_pass": first,
        "after_two": second,
        "retained": retained,
        "missed": np.flatnonzero(~settled).tolist(),
        "tray_contacts": int(supported.sum()),
        "max_final_drift_mm": round(float(drift.max()), 3),
        "peak_compression_mm": round(float(q[:, 73:START:2].max()) * 1000, 3),
        "min_clearance_mm": round(float(height[final].min()), 3),
        "lip_height_mm": round(float(pan[-1, 2]) * 1000, 3),
        "brush_return_load_n": round(float(pressure[final].mean()), 4),
        "finger_load_min_n": [
            round(float(x), 3) for x in [left[95:].min(), right[96:685].min()]
        ],
        "brush_bead_peaks_n": np.round(peaks, 4).tolist(),
        "tip_stiffness_n_m": round(float(record["stiffness"]), 3),
        "peak_deflection_mm": round(float(abs(tufts).max()) * 1000, 3),
        "return_deflection_mm": round(float(abs(tufts[365:390]).max()) * 1000, 3),
        "penetration_mm": round(float(record["peak"]) * 1000, 4),
        "deepest": str(record["peak_pair"]),
        "at_s": round(float(record["peak_time"]), 4),
        "arm_speed_rad_s": round(float(record["arm_speed"]), 4),
        "hz": int(record["hz"]),
        "control": str(record["control"]),
        "seed": int(record["seed"]),
        "young_pa": float(record["young_pa"]),
        "backend": "Newton SolverMuJoCo (CUDA)",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    with np.load(p.parse_args().record, allow_pickle=False) as data:
        result = evaluate(data)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["success"] else 1)
