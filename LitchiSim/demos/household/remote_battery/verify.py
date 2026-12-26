"""Verify both insertions, release, and mechanical engagement of the lid."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from .lid import HALF_HEIGHT, SEAT_HEIGHT, keepers, panels
from .motion import END
from .terminal import (
    BACK_SLOPE,
    CELL_END,
    CUT_LENGTH,
    SEAT,
    SLOT,
    STROKE,
    TIP_END,
    D,
    L,
    R,
    W,
    Y,
    Z,
    outline,
    rear_clearance,
)


def relative(assembly, offset):
    case = Rotation.from_quat(assembly[:, 3:7], scalar_first=True).inv()
    pos = case.apply(assembly[:, offset : offset + 3] - assembly[:, :3])
    rot = case * Rotation.from_quat(
        assembly[:, offset + 3 : offset + 7], scalar_first=True
    )
    return pos, rot


def clearances(assembly, i):
    """Check the two opposing bays in their own coordinates at integration rate."""
    pos, rot = relative(assembly, 9 + 14 * i)
    sign = np.array([1 - 2 * i, 1 - 2 * i, 1])
    axis = rot.as_matrix()[:, :, 0] * sign
    p = pos * sign
    stroke = assembly[:, 7 + i]
    x, y = outline(stroke)
    travel = y[:, -1] - L / 2
    length = np.hypot(np.diff(x, axis=-1), np.diff(y, axis=-1)).sum(axis=-1)
    # The guides and the two straight tongues touch at the bearing. Their
    # slopes are constant, so the far end bounds the remaining clearance.
    fits = bool(
        np.all(
            (travel > 0)
            & (travel < SLOT)
            & (x[:, -1] >= SEAT - BACK_SLOPE * travel)
            & (x[:, -1] < SEAT + 0.0001)
        )
        and np.max(abs(length - CUT_LENGTH)) < 1e-8
    )
    # Project the blade onto the cell axis. During transfer the cell can
    # also pass above or behind the terminal. Check separation on those
    # axes too, bounding the whole cell including its raised positive pole.
    front = x * axis[:, :1] + (Y + y) * axis[:, 1:2]
    top = (
        front.max(1)
        + np.maximum(-D * axis[:, 0], 0)
        + (Z + R) * axis[:, 2]
        + W / 2 * np.abs(axis[:, 2])
    )
    end = (p * axis).sum(1) - CELL_END
    low = (
        p
        + np.minimum(-CELL_END * axis, TIP_END * axis)
        - R * np.sqrt(np.maximum(0, 1 - axis**2))
    )
    high = (
        p
        + np.maximum(-CELL_END * axis, TIP_END * axis)
        + R * np.sqrt(np.maximum(0, 1 - axis**2))
    )
    gap = np.maximum.reduce(
        [
            end - top,
            x.min(axis=1) - D - high[:, 0],
            low[:, 2] - (Z + R + W / 2),
            low[:, 1] - Y - y[:, -1],
            Y + y[:, 0] - high[:, 1],
        ]
    )
    return float(rear_clearance(stroke).min()), float(gap.min()), fits


def undercuts(pos, rot):
    """Test the centre of every tongue against its matching retaining lip."""
    tabs = {
        name[3:]: (np.array(center), size)
        for name, center, size, _ in panels()
        if name.startswith("tab")
    }
    engaged = np.ones((len(pos), 4), dtype=bool)
    for j, (name, center, size, _) in enumerate(keepers()):
        local, extent = tabs[name[6:]]
        top = pos * 1000 + rot.apply(local + [0, 0, extent[2] / 2])
        inside = np.all(abs(top[:, :2] - center[:2]) < np.array(size[:2]) / 2, axis=1)
        below = center[2] - size[2] / 2 - top[:, 2]
        engaged[:, j] = inside & (below > 0) & (below < 1.1)
    return engaged.all(axis=0).sum()


def lift_test(record, pose, hz):
    """In a separate simulation, pull on the released lid for 45 ms.

    Start at rest at the last observed pose. No hand touches the cover
    during this check. A seated tab can travel through the moulding clearance
    before its upper face reaches the corresponding lip.
    """
    import mujoco as mj

    from .scene import make

    m = make(1 / hz, float(record["shift"]))
    d = mj.MjData(m)
    d.qpos[:] = pose
    mjcf.kinematics(m, d)
    d.xfrc_applied[m.body("cover").id, 2] = 0.40
    stroke = pose[76] - pose[60]
    rise = 0.0
    caught = set()
    names = [m.geom(k).name for k in range(m.ngeom)]
    k = float(record["stiffness"])
    for _ in range(round(hz * 0.045)):
        d.qfrc_applied[:58] = d.qfrc_bias[:58]
        d.qfrc_applied[64:66] = -k * d.qpos[65:67]
        mjcf.advance(m, d)
        rise = max(rise, d.qpos[76] - d.qpos[60] - stroke)
        for (u, v), ef in zip(d.contact.geom, d.contact.efc_address, strict=True):
            a, b = sorted((names[u], names[v]))
            if (
                a.startswith("keeper")
                and b == "tab" + a[6:]
                and ef >= 0
                and d.efc_force[ef] > 0.001
            ):
                caught.add(a)
    if d.warning.number.any():
        raise RuntimeError("Unstable lid retention test")
    return float(rise * 1000), len(caught)


def _terminal_preload(record, loads, hz):
    """Return raw pole loads and the worst 10 ms mean absolute imbalance per cell."""
    sampled = loads[-40:, :2][:, :, [3, 6]]
    if "terminal_loads" not in record:
        # Older recordings store instantaneous samples only. Preserve their verdict.
        return sampled, np.abs(sampled[:, :, 0] - sampled[:, :, 1]).max(axis=0)
    poles = record["terminal_loads"]
    stride = hz // 100
    if (
        poles.shape != (40 * stride, 2, 2)
        or not np.isfinite(poles).all()
        or not np.array_equal(poles[::stride], sampled)
    ):
        raise ValueError("Expected both terminal forces at every step of the final 0.4 s")
    # Integrate the absolute force difference before averaging. Opposite errors
    # cannot cancel, and sliding by one substep covers every sample boundary.
    delta = np.abs(poles[:, :, 0] - poles[:, :, 1])
    impulse = np.vstack((np.zeros(2), np.cumsum(delta, axis=0, dtype=np.float64)))
    return poles, ((impulse[stride:] - impulse[:-stride]) / stride).max(axis=0)


def evaluate(record):
    q, loads = record["qpos"], record["loads"]
    a, depth = record["assembly"], record["terminal_depth"]
    hz = int(record["hz"])
    n = round(100 * END)
    if (
        q.shape != (n, 88)
        or loads.shape != (n, 4, 8)
        or depth.shape != (2, 2)
        or hz < 10000
        or hz % 100
        or a.shape != (round(END * hz), 30)
        or not all(np.isfinite(data).all() for data in (q, loads, a, depth))
        or not np.array_equal(a[:: hz // 100], q[:, 58:])
        or depth.min() < 0
    ):
        raise ValueError("Expected a complete finite episode")
    poles, imbalance = _terminal_preload(record, loads, hz)
    secs = np.arange(n) / 100
    body = q[:, 58:]
    brace = (loads[:, 3, :2] > 0.4).all(axis=1)
    clear = loads[:, :, :2].max(axis=(1, 2)) < 0.001
    check = {
        "starts_loose": bool(
            loads[20, :3, 2].min() > 0.08 and loads[20, 3, 2] > 1 and clear[20]
        )
    }
    report = []
    for i in range(2):
        stats = [clearances(a[j : j + 10000], i) for j in range(0, len(a), 10000)]
        wall, gap, fit = map(min, zip(*stats, strict=True))
        f = loads[:, i]
        pos, rot = relative(body, 9 + 14 * i)
        axis = rot.as_matrix()[:, :, 0]
        pitch = np.rad2deg(np.arcsin(np.clip(axis[:, 2], -1, 1)))
        lift = q[:, 69 + 14 * i] - q[0, 69 + 14 * i]
        pinch = (f[:, :2] > 0.15).all(axis=1)
        pickup = brace & pinch & (f[:, 2] < 0.001) & (lift > 0.035)
        stroke = body[:, 7 + i]
        peak = a[:, 7 + i].max()
        # The first cell must stay seated as the second one is inserted.
        held = secs >= (3.6 if i == 0 else 8.6)
        stable = (
            (abs(pos[:, 0]) < 0.00045)
            & (abs(pos[:, 1] - (1 - 2 * i) * Y) < 0.00085)
            & (abs(pos[:, 2] - Z - R) < 0.001)
            & (axis[:, 0] * (1 - 2 * i) > np.cos(np.deg2rad(2)))
        )
        end = f[-40:]
        if i == 0:
            insert = pinch & brace & (pitch > 6) & (f[:, 3] > 0.12) & (f[:, 4] < 0.001)
            check["negative_end_first"] = bool(
                insert.sum() >= 8
                and pickup.any()
                and np.flatnonzero(insert)[0] > np.flatnonzero(pickup)[0]
            )
            check["compression_and_recoil"] = bool(
                (pinch & (stroke > 0.00118) & (f[:, 3] > 0.25)).sum() >= 8
                and peak - stroke[-1] > 0.00028
            )
        else:
            incline = pinch & (pitch > 15) & (lift < 0.022) & (secs > 6)
            pressure = (
                (secs > 7.45)
                & (secs < 8.45)
                & (f[:, 1] > 0.15)
                & (f[:, 0] < 0.001)
                & brace
            )
            check["second_end_first"] = bool(
                incline.sum() > 8 and (pitch[710:740] > 5).all()
            )
            check["finger_press"] = bool(
                pressure.sum() >= 6
                and (pressure & (f[:, 3] > 0.18)).any()
                and f[745:845, 1].max() < 18
            )
        tag = f"cell_{i + 1}_"
        check[tag + "pickup"] = bool(pickup.sum() >= 40)
        check[tag + "strip"] = bool(
            fit and wall > 0 and gap > 0 and peak < STROKE and stroke[-1] > 0.00035
        )
        check[tag + "seated"] = bool(
            stable[held].all()
            and abs(pitch[-40:]).max() < 0.5
            and end[:, 5].mean() > 0.10
        )
        check[tag + "contacts"] = bool(
            poles[:, i].min() > 0.12
            and imbalance[i] < 0.06
            and depth[i].max() < 0.00005
        )
        check[tag + "retained"] = bool(
            np.ptp(pos[held], axis=0).max() < 0.0003 and f[held, :2].max() < 0.001
        )
        report.append(
            {
                "peak_lift_mm": float(lift.max() * 1000),
                "peak_compression_mm": float(1000 * peak),
                "released_compression_mm": float(1000 * stroke[-1]),
                "wall_gap_mm": wall * 1000,
                "blade_cell_gap_mm": gap * 1000,
                "terminal_overlap_mm": (depth[i] * 1000).tolist(),
                "preload_N": poles[:, i].mean(axis=0).tolist(),
                "preload_samples": len(poles),
                "preload_min_N": float(poles[:, i].min()),
                "preload_peak_difference_N": float(np.abs(poles[:, i, 0] - poles[:, i, 1]).max()),
                "preload_balance_error_N": float(imbalance[i]),
                "floor_N": float(end[:, 5].mean()),
                "final_position_mm": (pos[-1] * 1000).tolist(),
                "tilt_deg": float(pitch[-1]),
            }
        )
    f = loads[:, 2]
    p, rot = relative(body, 16)
    engaged = int(undercuts(p[-40:], rot[-40:]))
    lift = q[:, 76] - q[0, 76]
    slide = (p[1150, 0] - p[-1, 0]) * 1000
    check["cover_pickup"] = bool(
        (
            brace
            & (f[:, :2] > 0.12).all(1)
            & (f[:, 2] < 0.001)
            & (lift > 0.03)
            & (secs > 9.8)
        ).sum()
        >= 45
    )
    check["cover_slide"] = bool(
        slide > 5 and (f[1130:1200, 3] > 0.02).any() and (f[1150:1180, :2] > 0.12).all()
    )
    rise, caught = lift_test(record, q[-1], hz)
    check["cover_retained"] = bool(rise < 1.1 and caught == 4)
    check["cover_closed"] = bool(
        engaged == 4
        and np.abs(p[-40:, :2] * 1000).max() < 1.1
        and np.max(abs(p[-40:, 2] * 1000 - SEAT_HEIGHT - HALF_HEIGHT)) < 0.15
        and np.rad2deg(rot[-40:].magnitude()).max() < 0.6
        and f[-40:, 3].min() > 0.08
    )
    check["free_after_release"] = bool(
        clear[-40:].all()
        and loads[-40:, 3, 2].min() > 1.25
        and np.ptp(p[-40:], axis=0).max() < 0.00012
    )
    check["clearance"] = bool(
        loads[:, 3, 3:].max() < 0.001
        and f[:, 6:].max() < 0.001
        and float(record["depth"]) < 0.00055
    )
    return {
        "success": all(check.values()),
        "checks": check,
        "cells": report,
        "cover_lift_mm": float(lift.max() * 1000),
        "cover_slide_mm": float(slide),
        "tabs_engaged": engaged,
        "lift_test_mm": rise,
        "loaded_tabs": caught,
        "cover_position_mm": (p[-1] * 1000).tolist(),
        "cover_overlap_mm": float(record["lid_depth"] * 1000),
        "press_N": float(loads[745:845, 1, 1].max()),
        "penetration_mm": float(record["depth"] * 1000),
        "deepest_contact": str(record["deepest_contact"]),
        "deepest_time_s": float(record["deepest_time"]),
        "stiffness_N_m": float(record["stiffness"]),
        "hz": hz,
        "control": str(record["control"]),
        "shift_m": float(record["shift"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--expect-failure", action="store_true")
    args = parser.parse_args()
    with np.load(args.recording / "record.npz", allow_pickle=False) as data:
        result = evaluate(data)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["success"] == args.expect_failure:
        raise SystemExit("Unexpected seating outcome")


if __name__ == "__main__":
    main()
