"""Offline contact and trajectory audit for recorded rinsing episodes."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .drive import role
from .model import FLOOR, FPS, N, build, slice_hull
from .water import AREA


def contact_map(model, q, v, active):
    """Reconstruct pre-integration collisions of world zero at the saved ticks."""
    d = mj.MjData(model)
    roles = np.array([role(model.geom(i).name) for i in range(model.ngeom)])
    digits = np.zeros((len(q), 2, 5), bool)
    rounded = []
    support = np.zeros(len(q), bool)
    for t, (pose, speed) in enumerate(zip(q, v, strict=True)):
        d.qpos[:] = pose
        mj.mj_integratePos(model, d.qpos, speed, -model.opt.timestep)
        mj.mj_fwdPosition(model, d)
        for a, b in roles[d.contact.geom]:
            x, y = sorted((a, b))
            if 0 <= x < 10 and y == 10 + x // 5:
                digits[t, x // 5, x % 5] = True
            if 10 <= x <= 12 and y == 14:
                support[t] = True
        # The recording contains float32 q and v after integration. Undoing
        # the step in double precision can put a loaded pad just outside
        # the wall. Check only that digit and its own wall, and report any
        # gap within a float32 rounding unit per body at metre scale.
        for hand, finger in np.argwhere(active[t] & ~digits[t]):
            wall = model.geom(f"dish_wall{2 * hand - 1}").id
            distance = min(
                mj.mj_geomDistance(model, d, int(g), wall, 0.001, None)
                for g in np.flatnonzero(roles == 5 * hand + finger)
            )
            if 0 <= distance <= 2.0 * np.finfo(np.float32).eps:
                digits[t, hand, finger] = True
                rounded.append(
                    {
                        "frame": t,
                        "hand": int(hand),
                        "digit": int(finger),
                        "gap_m": float(distance),
                    }
                )
    return digits, support, rounded


def audit(path):
    report = json.loads((path / "episode.json").read_text())
    with (
        np.load(path / "states.npz") as trace,
        np.load(path / "metrics.npz") as metrics,
    ):
        data = dict(trace)
        hist = dict(metrics)
    if not all(np.isfinite(a).all() for a in [*data.values(), *hist.values()]):
        raise ValueError("Nonfinite record")
    p = report["parameters"]
    model, _, speed = build(1 / p["hz"])
    q, v = data["q"], data["v"].astype(float)
    assert len(q) == report["frames"] and report["fps"] == FPS
    assert hist["success"].shape == (len(q), report["worlds"])
    np.testing.assert_array_equal(hist["success"][-1], report["completion"])
    np.testing.assert_array_equal(hist["load"][:, 0], data["load"])
    f = data["load"]

    dish = q[:, N : N + 7]
    food = q[:, N + 7 :].reshape(len(q), 2, 7)
    inv = Rotation.from_quat(dish[:, [4, 5, 6, 3]]).inv().as_matrix()
    rel = np.einsum("tij,tkj->tki", inv, food[:, :, :3] - dish[:, None, :3])
    np.testing.assert_allclose(rel, hist["centres"][:, 0], atol=2.0e-7)
    # Clearance of the lowest actual hull vertex, even on a bevel.
    orientation = Rotation.from_quat(food[:, :, [4, 5, 6, 3]].reshape(-1, 4))
    basis = orientation.as_matrix().reshape(-1, 2, 3, 3)
    vertical = np.einsum("ti,tkij->tkj", inv[:, 2], basis)
    cosine = np.clip(np.abs(vertical[:, :, 2]), 0.0, 1.0)
    lowest = (vertical @ slice_hull().T).min(axis=2)
    clearance = rel[:, :, 2] - FLOOR + lowest
    if p["flow_lpm"] == 0.0:
        np.testing.assert_array_equal(data["fluid_wrench"], 0.0)
    active = f[:, :10].reshape(len(q), 2, 5) > np.array([0.20, 0.15, 0.15, 0.15, 0.15])
    digits, rails, rounded = contact_map(model, q, v, active)
    missing = np.argwhere(active & ~digits)
    if len(missing):
        raise ValueError(
            f"{path.name} missing {len(missing)} active contacts at {missing[:4]}"
        )
    assert not ((f[:, 12] > 2.0) & ~rails).any()
    grip = active[:, :, 0] & (active[:, :, 1:].sum(2) >= 2)
    lifted = (
        grip.all(1)
        & (f[:, 10:12] > 0.30).all(1)
        & (dish[:, 2] > 0.052)
        & (f[:, 12] < 0.05)
    )
    np.testing.assert_array_equal(grip, hist["held"][:, 0])
    np.testing.assert_array_equal(lifted, hist["supported"][:, 0])
    w = hist["water"]
    residual = w[:, :, 0] - w[:, :, [3, 4, 5, 6]].sum(axis=2)
    assert np.max(abs(residual)) < 1.0e-10 and np.max(w[:, :, 8]) < 1.0e-10
    assert not (hist["overflow"].any() or hist["pool_flag"].any())
    assert data["depth"].min() >= 0 and data["volume"].min() >= 0
    np.testing.assert_allclose(
        data["depth"].sum(1) * AREA, w[:, 0, 5], rtol=1.0e-6, atol=1.0e-12
    )
    np.testing.assert_allclose(data["volume"].sum(1), w[:, 0, 4], atol=1.0e-12)
    np.testing.assert_allclose(
        w[-1, :, 0], p["flow_lpm"] / 60000 * len(q) / FPS, rtol=1.0e-6
    )
    received = np.diff(w[:, :, 1:3], axis=0, prepend=0.0)
    assert np.min(received) >= 0.0
    on_target = np.cumsum(received * hist["supported"][:, :, None], axis=0)
    np.testing.assert_allclose(on_target, hist["exposure"], atol=1.0e-12)
    np.testing.assert_allclose(data["dose"].min(2), hist["minimum"][:, 0], atol=1.0e-12)
    passed = hist["success"][-1]
    if passed.any():
        for key in ("inside", "legal"):
            assert hist[key][:, passed].all()
        for key in ("lifted", "returned", "washed", "still", "released"):
            assert hist[key][-8:, passed].all()
        assert np.min(on_target[-1, passed]) >= 45.0e-6
        assert np.min(hist["minimum"][-1, passed]) >= 6.0e-6
        assert np.min(w[-1, passed, 5]) > 120.0e-6
        assert np.max(w[-1, passed, 3]) < 2.0e-6
    speed_ratio = float((abs(v[:, :N]) / speed).max())
    torque_ratio = float((abs(data["effort"]) / model.actuator_ctrlrange[:, 1]).max())
    if passed[0]:
        assert speed_ratio <= 1.00001 and torque_ratio <= 1.00001
    return {
        "worlds": len(passed),
        "completed": int(passed.sum()),
        "failed": np.flatnonzero(~passed).tolist(),
        "min_supported_direct_ml": (on_target[-1].min(0) * 1.0e6).tolist(),
        "min_dose_ml": float(hist["minimum"][-1].min() * 1.0e6),
        "max_return_error_mm": float(1000 * hist["error"][-1].max()),
        "max_balance_error_m3": float(w[:, :, 8].max()),
        "peaks": dict(
            zip(
                report["peak_fields"],
                np.max(report["peak"], axis=0).tolist(),
                strict=True,
            )
        ),
        "world_zero": {
            "roundoff_checks": rounded,
            "confirmed_digits": int(active.sum()),
            "support_frames": int(lifted.sum()),
            "max_slice_clearance_mm": (clearance.max(0) * 1000).tolist(),
            "max_slice_tilt_deg": np.rad2deg(np.arccos(cosine)).max(0).tolist(),
            "clear_of_floor_frames": ((clearance > 0.0005) & lifted[:, None])
            .sum(0)
            .tolist(),
            "peak_height_mm": float(dish[:, 2].max() * 1000.0),
            "peak_slip_mm": (
                np.linalg.norm(rel - rel[:1], axis=2).max(0) * 1000
            ).tolist(),
            "vertical_force_end_N": float(f[-1, 12]),
            "speed_ratio": speed_ratio,
            "torque_ratio": torque_ratio,
            "direct_ml": (w[-1, 0, 1:3] * 1.0e6).tolist(),
            "dish_ml": float(w[-1, 0, 5] * 1.0e6),
            "spill_ml": float(w[-1, 0, 3] * 1.0e6),
            "in_air_ml": float(w[-1, 0, 4] * 1.0e6),
            "sink_ml": float(w[-1, 0, 6] * 1.0e6),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(
            {path.name: audit(path) for path in args.records}, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
