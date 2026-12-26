"""Calibrate the Sharpa Wave power grasp around the shovel's round shaft.

    python -m demos.household.shovel_snow.tools.design_grip [--radius 0.015]

Searches finger and thumb flexion for a wrap whose visual surfaces touch a cylinder
(axis along the hand's local y, across the fingers) with at most ``--max-pen`` of
penetration, and prints the joint overrides and the cylinder axis in the TCP frame
for ``configs/shovel_snow.yaml`` (``grip.joints`` and ``grip.axis_in_tcp``). The
official right Wave mirrors the left one across its y = 0 plane, so the same
values hold for both hands.
"""
from __future__ import annotations

import argparse
import itertools

import mujoco
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot.workcell.kinematics import profile_by_joint_name

LEFT_WAVE = "data/runtime/robots/sharpa_wave_official/wave_01/left_sharpa_wave/left_sharpa_wave_with_flange.xml"
TCP_Z = 0.0295 + 0.04          # hand root -> TCP along the root z axis (kinematics._C_MC_OFFSET + _TCP_OFFSET)
FINGERS = ("index", "middle", "ring", "pinky")


def hand_points(model, data, q):
    """Visual vertices per geom (TCP frame) for hand joint positions ``q``."""
    data.qpos[:] = q
    mjcf.kinematics(model, data)
    out = {}
    for g in range(model.ngeom):
        if int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH) or model.geom_group[g] >= 3:
            continue
        mid = int(model.geom_dataid[g])
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        w = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}"
        out[name] = w - (0.0, 0.0, TCP_Z)
    return out


def joint_q(model, base, overrides):
    q = np.zeros(model.nq)
    values = dict(base)
    values.update(overrides)
    for name, value in values.items():
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo, hi = model.jnt_range[j]
        q[model.jnt_qposadr[j]] = np.clip(value, lo, hi) if model.jnt_limited[j] else value
    return q


def fit_axis(points, radius, max_pen, contact_band):
    """Best axis (x0, z0) for a y-aligned cylinder: most geoms in contact, none penetrating."""
    gx, gz = np.meshgrid(np.arange(0.0, 0.09, 0.002), np.arange(0.0, 0.14, 0.002), indexing="ij")
    gx, gz = gx.ravel(), gz.ravel()
    gaps = np.stack([
        (np.hypot(p[::max(1, len(p) // 300), 0, None] - gx, p[::max(1, len(p) // 300), 2, None] - gz) - radius).min(0)
        for p in points.values()])                       # (geoms, grid)
    ok = gaps.min(0) >= -max_pen
    touch = gaps < contact_band
    score = touch.sum(0) - 10.0 * np.where(touch, gaps, 0.0).sum(0)
    score[~ok] = -np.inf
    i = int(np.argmax(score))
    if not np.isfinite(score[i]):
        return None
    return int(touch[:, i].sum()), float(np.where(touch[:, i], gaps[:, i], 0.0).sum()), gx[i], gz[i]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, default=0.015)
    ap.add_argument("--max-pen", type=float, default=0.0012)
    ap.add_argument("--band", type=float, default=0.0025)
    args = ap.parse_args(argv)
    model = mujoco.MjModel.from_xml_path(LEFT_WAVE)
    data = mujoco.MjData(model)
    base = profile_by_joint_name("OPEN")
    results = []
    for mcp, pip, dip, tcmc, tmcp, tip in itertools.product(
            (0.7, 0.85, 1.0, 1.15), (0.9, 1.1, 1.3, 1.5), (0.5, 0.8), (1.2, 1.45), (0.3, 0.6), (0.3, 0.6)):
        over = {}
        for f in FINGERS:
            over.update({f"left_{f}_MCP_FE": mcp, f"left_{f}_PIP": pip, f"left_{f}_DIP": dip})
        over.update({"left_thumb_CMC_FE": tcmc, "left_thumb_CMC_AA": -0.25, "left_thumb_MCP_FE": tmcp,
                     "left_thumb_IP": tip})
        pts = hand_points(model, data, joint_q(model, base, over))
        best = fit_axis(pts, args.radius, args.max_pen, args.band)
        if best is not None:
            results.append((best[0], best[1], over, best[2], best[3]))
    results.sort(key=lambda r: (-r[0], r[1]))
    for touching, total, over, x0, z0 in results[:5]:
        print(f"touching={touching} sum_gap={total:.4f} axis_in_tcp=[{x0:.3f}, 0.0, {z0:.3f}]")
        print("  ", {k: round(v, 3) for k, v in over.items() if "index" in k or "thumb" in k})
    touching, total, over, x0, z0 = results[0]
    pts = hand_points(model, data, joint_q(model, base, over))
    for name, p in pts.items():
        d = np.hypot(p[:, 0] - x0, p[:, 2] - z0) - args.radius
        if d.min() < args.band:
            print(f"   {name:32s} min gap {1000 * d.min():6.2f} mm")


if __name__ == "__main__":
    main()
