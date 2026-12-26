"""Check a recorded world against independent MuJoCo contact geometry offline."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot.sharpa_wave import DIGITS, SIDES, N

from .model import (
    GLOBE,
    LEAD,
    LENGTH,
    LIP,
    PLANE,
    SEAT,
    SHOULDER,
    SOCKET,
    build,
)


def audit(path):
    report = json.loads((path / "episode.json").read_text())
    with np.load(path / "states.npz") as f:
        r = dict(f)
    with np.load(path / "metrics.npz") as f:
        metrics = {k: f[k][:, 0] for k in f.files}
    p = report["parameters"]
    m, _, _ = build(1.0 / p["hz"], p["travel"], p["drag"], p["detent"])
    d = mj.MjData(m)
    q = r["q"]
    if len(q) != report["frames"] or not all(
        np.isfinite(v).all() for v in (metrics | r).values()
    ):
        raise ValueError("Incomplete or nonfinite recording")
    if not np.array_equal(r["load"], metrics["loads"]) or not np.array_equal(
        r["lit"], metrics["lit"]
    ):
        raise ValueError("Mismatched recordings")
    if (np.abs(r["effort"]) > m.actuator_ctrlrange[:, 1] + 1.0e-5).any():
        raise ValueError("Out of range actuator effort")
    span = m.jnt_range[:N]
    if (q[:, :N] < span[:, 0] - 1.0e-5).any() or (q[:, :N] > span[:, 1] + 1.0e-5).any():
        raise ValueError("Robot joint limit")
    # Reconstruct contacts before the last integration at each sample, including
    # quaternion integration in the six-DOF adapter frame. No GPU force replay.
    pad, stand, other = 0.0, 0.0, 0.0
    seen = np.zeros((len(q), 14), bool)
    names = [m.geom(i).name for i in range(m.ngeom)]
    fingers = {
        n: 5 * a + j
        for a, side in enumerate(SIDES)
        for j, digit in enumerate(DIGITS)
        for n in names
        if n.startswith(f"{side}_{digit}_")
    }
    for i, x in enumerate(q):
        d.qpos[:] = x
        mj.mj_integratePos(m, d.qpos, r["v"][i].astype(float), -m.opt.timestep)
        mjcf.kinematics(m, d)
        for c in d.contact:
            a, b = [names[j] for j in c.geom]
            depth = -float(c.dist)
            if b in fingers:
                a, b = b, a
            if a in fingers and b in (
                ("grip", "lens", "shoulder") if fingers[a] < 5 else ("housing",)
            ):
                seen[i, fingers[a]] = True
                pad = max(pad, depth)
                continue
            if a.startswith(("nest_", "outlet_")):
                a, b = b, a
            if b.startswith(("nest_", "outlet_")) and (
                a in ("housing", "pin0", "pin1") or a.startswith("bead")
            ):
                stand = max(stand, depth)
                if a != "housing":
                    pin = a[3] if a.startswith("pin") else a[4]
                    if b == "outlet_terminal" + pin:
                        seen[i, 10 + int(pin)] = True
                    if b.startswith("outlet_clip" + pin):
                        seen[i, 12 + int(pin)] = True
                continue
            other = max(other, depth)
    f = r["load"]
    opposed = (f[:, [0, 5]] > 0.25) & (
        f[:, :10].reshape(-1, 2, 5)[:, :, 1:].max(2) > 0.25
    )
    rise = q[:, 60] - PLANE
    dist = np.linalg.norm(q[:, 58:60] - SOCKET[:2], axis=1)
    connected = (f[:, 10:12].min(1) > 0.04) & (abs(rise) < 0.002) & (dist < 0.006)
    seated = (q[:, 65] >= p["travel"] - 0.045) & (
        q[:, 66] > (p["travel"] - 0.055) * LEAD / (2 * np.pi)
    )
    clearance = (GLOBE - SHOULDER - LIP) - q[:, 66]
    if not np.allclose(clearance, metrics["clearance"], atol=1e-8):
        raise ValueError("Incorrect shoulder separation")
    seated &= abs(clearance) < 0.000035
    if (
        not np.array_equal(seated, metrics["seated"])
        or abs(SEAT - GLOBE + SHOULDER + LIP) > 1.0e-8
    ):
        raise ValueError("Invalid seating stop")
    if not np.allclose(q[:, 69:73], metrics["flex"]) or not np.array_equal(
        f[:, 13], metrics["detent_z"]
    ):
        raise ValueError("Inconsistent detent sensors")
    if ((f[:, 15:17] > 0.05) & ~seen[:, 12:14]).any():
        raise ValueError("Loaded spring without corresponding blade contact")
    if not p["detent"] and (np.any(f[:, 13]) or seen[:, 12:14].any()):
        raise ValueError("Unexpected load with clips disabled")
    lit = connected & seated & report["powered"]
    if not np.array_equal(lit, r["lit"]) or not np.array_equal(
        connected, metrics["connected"]
    ):
        raise ValueError("Invalid electrical state")
    if not np.array_equal(opposed, metrics["held"]):
        raise ValueError("Invalid opposition state")
    if (connected & ~seen[:, 10:12].all(1)).any():
        raise ValueError("Missing blade contact")
    missing = ((f[:, :10] > 0.25) & ~seen[:, :10]).sum()
    slack = abs(q[:, 66] - q[:, 65] * LEAD / (2 * np.pi)).max()
    transitions = np.diff(np.r_[False, lit, False].astype(int))
    intervals = np.column_stack(
        [np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)]
    )
    if report["completion"][0]:
        if len(intervals) < 2 or not lit[-8:].all() or (f[-8:, :10] >= 0.01).any():
            raise ValueError("Missing second test or unsupported final hold")
        start, end = intervals[0]
        if p["detent"] and (
            f[:start, 13].max() <= 0
            or f[start : intervals[-1, 0], 13].min() >= 0
            or f[end : intervals[-1, 0], 13].max() <= 0
        ):
            raise ValueError("Missing clip reactions")
        carried = (rise > 0.026) & opposed[:, 0] & seated
        unplugged = (rise > LENGTH + 0.006) & ~connected & opposed[:, 0]
        if (
            not (opposed.all(1) & (r["v"][:, 64] > 0.1) & (q[:, 65] > 0.3)).any()
            or not carried[:start].any()
            or not unplugged[end : intervals[-1, 0]].any()
        ):
            raise ValueError("Invalid assembly, carry or unplug sequence")
        if (
            slack >= 0.00005
            or pad >= 0.001
            or stand >= 0.00075
            or other >= 0.0005
            or missing
        ):
            raise ValueError(
                f"Contact check failed {slack=} {pad=} {stand=} {other=} {missing=}"
            )
    return {
        "frames": len(q),
        "final_shoulder_gap_mm": float(clearance[-1] * 1000),
        "peak_clip_z_N": [float(f[:, 13].min()), float(f[:, 13].max())],
        "peak_spring_motion_mm": (q[:, 69:73].max(axis=0) * 1000).tolist(),
        "spring_contact_frames": seen[:, 12:14].sum(0).tolist(),
        "completed": report["completion"][0],
        "on_intervals_exclusive_end": intervals.tolist(),
        "opposition_frames": opposed.sum(0).tolist(),
        "feed_error_mm": float(slack * 1000),
        "pad_overlap_mm": pad * 1000,
        "fixture_overlap_mm": stand * 1000,
        "other_overlap_mm": other * 1000,
        "unconfirmed_loaded_digits": int(missing),
        "confirmed_conducting_frames": int(connected.sum()),
        "final_terminal_N": f[-1, 10:12].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, nargs="+")
    opt = parser.parse_args()
    print(json.dumps({str(p): audit(p) for p in opt.record}, indent=2))


if __name__ == "__main__":
    main()
