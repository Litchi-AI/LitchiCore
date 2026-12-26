"""Verify transfer of load at contact rate, and support after the hands withdraw."""

import json
from pathlib import Path

import numpy as np

from .scene import FLOOR, NECK, RADIUS, M
from .simulate import BASE, LF, LT, RF, RT, SIDE, TABLE


def blade_contact(data):
    """Read actual leaf-petal contacts and local tip motion, including rebound."""
    names = data["blades"]
    rows = data["touches"]
    hz = int(data["hz"])
    valid = rows[(rows[:, 1:3] >= 0).all(1)]
    a, b = valid[:, 1:3].astype(int).T
    leaf = np.char.startswith(names, "leaf")
    petal = np.char.startswith(names, "petal")
    use = (leaf[a] & petal[b]) | (petal[a] & leaf[b])
    if not np.any(use):
        return {"duration_s": 0.0}
    touch = valid[use]
    steps = touch[:, 0].astype(int)
    loads = np.bincount(steps, weights=touch[:, 5], minlength=len(data["normal"]))
    idx = np.unique(touch[:, 1:3].astype(int))
    first, last = steps[0] / hz, steps[-1] / hz
    times = np.arange(len(data["flex"])) / 100
    before = max(0, np.searchsorted(times, first) - 1)
    during = (times >= first) & (times <= last + 0.012)
    if not during.any():
        during[before] = True
    diff = np.linalg.norm(data["flex"] - data["flex"][before], axis=2) / M
    recovery = np.searchsorted(times, last + 0.30)
    return {
        "organs": names[idx].tolist(),
        "start_s": first,
        "end_s": last,
        "duration_s": float(np.sum(loads > 0) / hz),
        "normal_impulse_mNs": float(loads.sum() * 1000 / hz),
        "peak_normal_mN": float(loads.max() * 1000),
        "peak_overlap_mm": float(touch[:, 6].max() / M),
        "tip_motion_mm": {str(names[i]): float(diff[during, i].max()) for i in idx},
        "residual_after_300ms_mm": (
            {str(names[i]): float(diff[recovery, i]) for i in idx}
            if recovery < len(times)
            else None
        ),
    }


def evaluate(data):
    hz = int(data["hz"])
    n = data["normal"]
    f = data["force"]
    w = float(data["weight"])
    t = np.arange(len(n)) / hz
    ts = np.arange(len(data["world"])) / 100

    def window(a, b):
        return (t >= a) & (t < b)

    def first(mask):
        i = np.flatnonzero(mask)
        return float(t[i[0]]) if i.size else None

    left = (n[:, LT] > 0.05) & (n[:, LF] > 0.05)
    right = (n[:, RT] > 0.05) & (n[:, RF] > 0.05)
    sole = window(1.33, 3.66)
    both = left & right
    end = t >= t[-1] - 0.3
    free = n[:, :4].sum(1) < 0.001
    transfer = f[sole, RT : RF + 1, 2].sum(1).mean()
    support = f[end, BASE:TABLE, 2].sum(1).mean()
    q = data["qpos"]
    world = data["world"][:, 0] / M
    local = data["local"] / M
    base = local[-1, :, 0]
    # Find a downward crossing, even if the cut end passes outside the mouth.
    cut = local[:, 0, 0]
    near = cut[:, 2] - NECK
    down = np.flatnonzero((near[:-1] >= 0) & (near[1:] < 0))
    crossing = entry_time = None
    if down.size:
        idx = down[0]
        alpha = near[idx] / (near[idx] - near[idx + 1])
        xy = (1 - alpha) * cut[idx, :2] + alpha * cut[idx + 1, :2]
        crossing = float(np.linalg.norm(xy))
        entry_time = float(ts[idx] + alpha / 100)
    chord = world[:, -1] - world[:, 0]
    u = chord / np.linalg.norm(chord, axis=1)[:, None]
    bow = np.linalg.norm(np.cross(world - world[:, :1], u[:, None]), axis=2).max(1)
    first_release = first((t > 2.0) & free) or float("inf")
    sway = np.ptp(world[-30:, -1], axis=0)
    checks = {
        "left_grasp": left[window(0.25, 0.75)].mean() > 0.99,
        "overlap": both.sum() / hz > 0.04,
        "carry": right[sole].mean() > 0.99
        and not left[sole].any()
        and 0.85 * w < transfer < 1.15 * w,
        "entry": cut[:, 2].max() > NECK + 30
        and crossing is not None
        and crossing < 30
        and entry_time < first_release,
        "release": free[t >= 6.0].all() and n[:, TABLE].max() < 0.001,
        "supported": n[end, BASE].mean() > 0.03
        and n[end, SIDE].mean() > 0.02
        and abs(support - w) < 0.03,
        "settled": np.linalg.norm(sway) < 3
        and np.all(np.abs(base[:, 2] - FLOOR - RADIUS) < 1.5)
        and np.all(np.linalg.norm(base[:, :2], axis=1) < 46)
        and np.all(local[-1, :, -1, 2] > NECK + 80),
        "clearance": data["other"] < 0.01 and data["depth"] < 0.0006,
        "upright": np.linalg.norm(q[-1, 58:61] - q[0, 58:61]) < 0.004
        and abs(q[-1, 61]) > 0.999,
    }
    return {
        "success": all(checks.values()),
        "leaf_petal": blade_contact(data),
        "control": str(data["control"]),
        "hz": hz,
        "young_pa": float(data["young_pa"]),
        "blade_stiffness": float(data["scale"]),
        "checks": {k: bool(v) for k, v in checks.items()},
        "weight_n": w,
        "hand_upward_n": transfer,
        "final_support_n": support,
        "shared_s": both.sum() / hz,
        "right_grasp_s": first(right),
        "mouth_offset_mm": crossing,
        "crossing_s": entry_time,
        "cut_end_peak_mm": world[:, 0, 2].max(),
        "base_contact_s": first(n[:, BASE] > 0.02),
        "last_finger_s": None if free.all() else float(t[~free][-1]),
        "end_height_mm": base[0, 2],
        "head_range_mm": float(np.linalg.norm(sway)),
        "peak_bend_mm": bow.max(),
        "final_bend_mm": bow[-1],
        "vase_motion_mm": np.linalg.norm(q[:, 58:61] - q[0, 58:61], axis=1).max() / M,
        "other_robot_contact_n": float(data["other"]),
        "penetration_mm": float(data["depth"]) / M,
    }


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        with np.load(Path(arg) / "record.npz", allow_pickle=False) as d:
            data = dict(d)
        assert data["flex"].shape == (len(data["qpos"]), len(data["blades"]), 3)
        assert all(np.isfinite(data[key]).all() for key in ("qpos", "flex", "touches"))
        result = evaluate(data)
        print(json.dumps(result, indent=2, allow_nan=False))
        assert result["success"] == (result["control"] == "default")
        if (
            result["success"]
            and result["blade_stiffness"] == 1
            and result["young_pa"] == 165e6
        ):
            hit = result["leaf_petal"]
            assert hit["duration_s"] > 0.05 and hit["end_s"] < result["last_finger_s"]
            assert hit["peak_normal_mN"] > 0 and hit["peak_overlap_mm"] < 0.35
            assert min(hit["tip_motion_mm"].values()) > 0.25
            for name, peak in hit["tip_motion_mm"].items():
                assert hit["residual_after_300ms_mm"][name] < 0.25 * peak
