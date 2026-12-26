"""Reconstruct sampled contacts, relative grip motion and independent task checks."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from litchisim.engine.robot.panda_grasp import coupled_pose

from .bench import PITCH, TRAVEL, build
from .motion import DURATION
from .station import pairs


def audit(path):
    with np.load(path / "states.npz", allow_pickle=False) as f:
        r = dict(f)
    tv = bool(r["tv"])
    q, f = r["q"], r["load"]
    if len(q) != round(DURATION[tv] * 25) or not all(
        np.isfinite(a).all() for a in r.values()
    ):
        raise ValueError("Incomplete or non-finite trajectory")
    m, _, _, _ = build(tv, 0.001)
    types = pairs(m, tv)
    d = mj.MjData(m)
    drift = np.zeros(2)
    angle = np.zeros(2)
    bad = 0
    seen = np.zeros_like(f, dtype=bool)
    for i, pose in enumerate(q):
        coupled_pose(m, d, pose, r["v"][i])
        for a in range(2):
            p = m.body(f"palm{a}").id
            t = m.body(f"tool{a}").id
            drift[a] = max(drift[a], np.linalg.norm(d.xpos[p] - d.xpos[t]))
            theta = 2.0 * np.arccos(np.clip(abs(d.xquat[p].dot(d.xquat[t])), 0.0, 1.0))
            angle[a] = max(angle[a], theta)
        for c in d.contact:
            k = types[tuple(c.geom)]
            if c.dist < 0.00001:
                seen[i, k] = True
            if k == 0 and c.dist < -0.0001:
                bad += 1
    okay = (
        not bad
        and (drift < 0.002).all()
        and (angle < 0.015).all()
        and (f[:, 11:13] > 1.0).all()
        and (r["invalid"] == 0).all()
        and (r["stop"] == 0).all()
        and (r["peak"][:, 0] <= 1.001).all()
        and (r["peak"][:, 1] <= 1.0e-4).all()
        and seen[:, 1].sum() > 2
    )
    out = {
        "frames": len(q),
        "lane": 0,
        "max_grip_translation_mm": (drift * 1000.0).tolist(),
        "max_grip_rotation_deg": np.degrees(angle).tolist(),
        "unexpected_contacts": bad,
        "min_grasp_force_N": f[:, 11:13].min(0).tolist(),
        "end_angle_deg": float(np.degrees(q[-1, 70])),
    }
    if tv:
        lead = PITCH / (2.0 * np.pi)
        feed = -q[:, 71::2]
        turn = -q[:, 72::2]
        err = float(np.max(abs(feed - turn * lead)))
        driven = (
            seen[:, 9:11]
            & (f[:, 9:11] > 0.1)
            & (q[:, 68, None] > 0.0004)
            & (r["u"][:, -1, None] < -0.0001)
        )
        okay = (
            okay
            and (driven.sum(0) > 3).all()
            and err < 0.00005
            and (abs(feed[-1] - TRAVEL) < 0.00006).all()
            and (abs(turn[-1] - TRAVEL / lead) < 0.15).all()
        )
        okay = (
            okay
            and abs(q[-1, 70] + np.pi / 2) < 0.012
            and seen[:, 2].sum() > 5
            and q[-1, 63] > 0.15
        )
        out.update(
            advance_mm=(1000 * feed[-1]).tolist(),
            turns=(turn[-1] / (2 * np.pi)).tolist(),
            thread_error_m=err,
            driven_frames=driven.sum(0).tolist(),
            peak_motor_torque_Nm=float(abs(r["u"][:, -1]).max()),
        )
    else:
        okay = (
            okay
            and abs(q[-1, 70] + np.pi) < 0.016
            and q[-1, 56] > 0.27
            and q[-1, 64] > 0.215
        )
        estimates = []
        for j, nominal in enumerate([330.0 * 680.0 / 1010.0, 1500.0 * 3300.0 / 4800.0]):
            left = 3 + j * 2
            real = (seen[:, left : left + 2] & (f[:, left : left + 2] > 0.12)).all(1)
            valid = real & (r["meter"][:, j + 2] > 0.18)
            samples = r["meter"][valid, 1]
            okay = (
                okay
                and len(samples) >= 5
                and np.all(abs(samples - nominal) < 0.01 * nominal)
            )
            estimates.append(float(np.median(samples)) if len(samples) else None)
        out.update(ohms=estimates, pad_force_N=f[:, 3:7].max(0).tolist())
    out["recorded_checks_pass"] = bool(okay and r["success"][-1])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    result = audit(ap.parse_args().path)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["recorded_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
