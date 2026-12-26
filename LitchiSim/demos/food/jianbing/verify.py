"""Score the saved substrate and contact records independently of the policy."""

import numpy as np

from .batter import CAPACITY, PLATE_CP, RHO, grid
from .scene import HALF, THICK, M


def intrusion(heights, tips, x, y, area):
    worst = 0.0
    for h, v in zip(heights, tips, strict=True):
        a = x - v[0]
        b = y - v[1]
        s = a * v[3] + b * v[4]
        normal = a * v[4] - b * v[3]
        mask = (np.abs(normal) < THICK * M * 0.5) & (np.abs(s) < HALF)
        excess = np.maximum(h[mask] - np.maximum(0.0, v[2] + s[mask] * v[5]), 0.0)
        worst = max(worst, float(excess.sum() * area * 1.0e6))
    return worst


def evaluate(data):
    h = data["final_h"]
    t = data["final_T"]
    x, y, dx = grid(len(h))
    area = dx**2
    if not all(
        np.all(np.isfinite(data[k]))
        for k in (
            "qpos",
            "tips",
            "loads",
            "reaction",
            "h",
            "T",
            "final_h",
            "final_T",
            "final_plate",
        )
    ):
        raise ValueError("Invalid recorded state")
    wet = h > 0.00025
    mm = h[wet] * 1.0e3
    palm = data["loads"]
    q = data["qpos"]
    f = data["reaction"][:, :3]
    rate = int(data["rate"])
    volume = area * 1.0e6 * h.sum()
    spill = float(data["spill_ml"])
    mass_error = abs(volume + spill - float(data["ml"]))
    hot_area = area * 1.0e4 * np.sum(wet & (t >= 60.0))
    heat = area * float(RHO) * float(CAPACITY) * np.sum((t - 22.0) * h)
    loss = (
        area
        * float(PLATE_CP)
        * (float(data["plate_c"]) - data["final_plate"].astype(float)).sum()
    )
    deficit = abs(heat - loss) / max(1.0, abs(loss))
    overlap = intrusion(data["h"], data["tips"][:: rate // 50], x, y, area)
    p10, p50, p90 = np.percentile(mm, [10, 50, 90]) if len(mm) else (0.0, 0.0, 0.0)
    coverage = wet[np.hypot(x, y) < 0.105].mean()
    spread = area * 1.0e4 * wet.sum()
    held = np.mean((palm[:, 0] > 0.03) & (palm[:, 1] > 0.03))
    support = np.mean(palm[:, 2] > 0.03)
    peak = np.linalg.norm(f, axis=1).max()
    move = np.linalg.norm(q[:, 58:61] - q[0, 58:61], axis=1).max() * 1e3
    checks = {
        "thin_continuous_layer": coverage > 0.98
        and spread > 405.0
        and 1.0 < p10 <= p90 < 3.2,
        "heated": hot_area > 260.0,
        "mass_and_energy": mass_error < 0.001 and spill < 0.05 and deficit < 0.003,
        "held_tools": held > 0.98 and support > 0.50 and move < 1.0,
        "blade_loaded_and_clear": peak > 0.015
        and palm[:, 3:].max() < 0.03
        and data["tips"][-1, 2] > 0.03,
        "resolved_contacts": overlap < 0.8 and data["overlap"].max() < 0.0003,
    }
    return {
        "control": str(data["control"]),
        "passed": all(checks.values()),
        "checks": {k: bool(v) for k, v in checks.items()},
        "area_cm2": float(spread),
        "inner_210mm_coverage": float(coverage),
        "thickness_mm_p10_p50_p90": list(map(float, [p10, p50, p90])),
        "area_above_60C_cm2": float(hot_area),
        "min_iron_C": float(data["final_plate"].min()),
        "heat_to_batter_J": float(heat),
        "heat_from_iron_J": float(loss),
        "volume_ml": float(volume),
        "spilled_ml": spill,
        "volume_error_ml": float(mass_error),
        "peak_film_force_N": float(peak),
        "opposed_grip_fraction": float(held),
        "left_handle_contact_s": float(support * len(palm) / data["hz"]),
        "peak_batter_inside_blade_ml_50Hz": overlap,
        "peak_contact_depth_mm": float(1e3 * data["overlap"].max()),
        "griddle_travel_mm": float(move),
        "peak_other_robot_contact_N": float(palm[:, 3].max()),
        "peak_blade_iron_contact_N": float(palm[:, 4].max()),
    }
