"""Offline contact and trajectory audit for recorded cake piping episodes."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .cream import COLUMNS, DX, ROWS
from .drive import role
from .model import AREA, BEARING, FPS, PARK, N, build


def contact_map(model, q, v):
    """Reconstruct pre-integration collisions of world zero at the saved ticks."""
    d = mj.MjData(model)
    roles = np.array([role(model.geom(i).name) for i in range(model.ngeom)])
    digits = np.zeros((len(q), 2, 5), bool)
    support = np.zeros(len(q), bool)
    for t, (pose, speed) in enumerate(zip(q, v, strict=True)):
        d.qpos[:] = pose
        mj.mj_integratePos(model, d.qpos, speed, -model.opt.timestep)
        mj.mj_fwdPosition(model, d)
        for a, b in roles[d.contact.geom]:
            x, y = sorted((a, b))
            if 0 <= x < 5 and y in (15, 16):
                digits[t, 0, x] = True
            if 8 <= x < 13 and y == 20:
                digits[t, 1, x - 8] = True
            if x == 15 and y == 17:
                support[t] = True
    return digits, support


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
    model, _, speed = build(1 / p["hz"], p["drag"])
    q, v = data["q"], data["v"].astype(float)
    assert len(q) == report["frames"] and report["fps"] == FPS
    assert hist["success"].shape == (len(q), report["worlds"])
    np.testing.assert_array_equal(hist["success"][-1], report["completion"])
    np.testing.assert_array_equal(hist["load"][:, 0], data["load"])
    f = data["load"]

    active = (f[:, [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]] > 0.15).reshape(len(f), 2, 5)
    digits, rests = contact_map(model, q, v)
    if (active & ~digits).any():
        raise ValueError(
            f"{path.name} missing colliding digits at {np.argwhere(active & ~digits)[:8]}"
        )
    assert not ((f[:, 14] > 0.75) & ~rests).any()
    c = hist["cream"]
    error = c[:, :, 0] - c[:, :, 1] - c[:, :, 2] - c[:, :, 17]
    assert abs(error).max() < 1e-10 and c[:, :, 8].max() < 1e-10
    assert np.diff(c[:, :, :3], axis=0).min() >= -1.0e-12
    assert data["surface"].min() >= 0.0
    np.testing.assert_allclose(data["surface"].sum(1), c[:, 0, 1], atol=1e-12)
    grid = data["surface"].reshape(len(f), ROWS, COLUMNS)
    section = grid.sum(1) / DX
    coverage = (section >= 9.0e-6).mean(1)
    np.testing.assert_allclose(coverage, hist["coverage"][:, 0], atol=1.0e-6)
    load = hist["load"]
    touch = load[:, :, 8:13].max(2) > 0.15
    strikes = touch.copy()
    for gap in range(1, 9):
        strikes[gap:] &= ~touch[:-gap]
    strokes = np.cumsum(strikes, axis=0)
    np.testing.assert_array_equal(strokes, hist["strokes"])
    grip = (load[:, :, 0] > 0.2) & ((load[:, :, 1:5] > 0.12).sum(2) >= 2)
    np.testing.assert_array_equal(grip, hist["held"])
    carried = (
        grip & (load[:, :, 6] > 0.45) & (hist["lift"] > 0.032) & (load[:, :, 14] < 0.05)
    )
    np.testing.assert_array_equal(carried, hist["supported"])
    delta = np.diff(c[:, :, 1], axis=0, prepend=0.0)
    delivered = np.cumsum(carried * delta, axis=0)
    np.testing.assert_allclose(delivered, hist["held_volume"], atol=1e-12)
    np.testing.assert_allclose(
        hist["error"][:, 0], np.linalg.norm(q[:, N : N + 3] - PARK, axis=1), atol=1.0e-7
    )
    np.testing.assert_allclose(
        hist["angle"][:, 0], data["initial"][0, BEARING] - q[:, BEARING], atol=1.0e-6
    )
    np.testing.assert_allclose(c[:, :, 13], AREA * c[:, :, 3], atol=1.0e-5)
    legal = hist["legal"]
    good = (
        (hist["coverage"] >= 0.95)
        & (delivered > 14.0e-6)
        & (c[:, :, 2] < 1.0e-6)
        & (c[:, :, 9] < 0.011)
        & (hist["angle"] > 2 * np.pi)
        & (strokes >= 3)
    )
    np.testing.assert_array_equal(hist["complete"], good)
    ready = good & hist["returned"] & legal
    success = ready.copy()
    success[:7] = False
    for start in range(1, 8):
        success[7:] &= ready[7 - start : len(ready) - start]
    np.testing.assert_array_equal(hist["success"], success)
    passed = success[-1]
    assert not (passed & ~legal.all(0)).any()
    speed_ratio = float((abs(v[:, :N]) / speed).max())
    torque_ratio = float((abs(data["effort"]) / model.actuator_ctrlrange[:, 1]).max())
    # Unintended contacts (e.g. the bag striking the platter after a drop)
    # also transfer impulse and are intentionally not credited to the hand.
    inertia = model.body_inertia[model.body("turntable").id].max()
    residual = hist["impulse"].sum(2) - inertia * hist["spin"]
    if legal.all():
        assert abs(residual).max() < 5.0e-5, abs(residual).max()
        assert speed_ratio <= 1.00001 and torque_ratio <= 1.00001
    if passed[0]:
        assert (f[-8:, :6] < 0.05).all() and (f[-8:, 14] > 0.75).all()
        assert (abs(v[-8:, N : N + 3]) < 0.012).all() and (
            abs(v[-8:, N + 3 : N + 6]) < 0.5
        ).all()
    connected = np.where(c[:, 0, 18] > 0.5)[0]
    return {
        "worlds": len(passed),
        "completed": int(passed.sum()),
        "failed": np.flatnonzero(~passed).tolist(),
        "min_coverage": float(hist["coverage"][-1].min()),
        "min_held_ml": float(delivered[-1].min() * 1.0e6),
        "max_return_error_mm": float(hist["error"][-1].max() * 1000),
        "max_balance_error_m3": float(c[:, :, 8].max()),
        "max_bearing_impulse_error_Nms": float(abs(residual).max()),
        "peaks": dict(
            zip(
                report["peak_fields"],
                np.max(report["peak"], axis=0).tolist(),
                strict=True,
            )
        ),
        "world_zero": {
            "digit_checks": int(active.sum()),
            "support_frames": int(carried[:, 0].sum()),
            "rim_samples": int(touch[:, 0].sum()),
            "stroke_count": int(strokes[-1, 0]),
            "turns": float(hist["angle"][-1, 0] / (2 * np.pi)),
            "connected_frames": len(connected),
            "peak_wall_mm": float(hist["wall"][:, 0].max() * 1000.0),
            "peak_depth_mm": float(c[-1, 0, 9] * 1000.0),
            "peak_pressure_pa": float(c[-1, 0, 15]),
            "max_measured_back_pa": float(c[:, 0, 10].max()),
            "sampled_peak_rate_ml_s": float(c[:, 0, 4].max() * 1.0e6),
            "emitted_ml": float(c[-1, 0, 0] * 1.0e6),
            "attached_ml": float(c[-1, 0, 1] * 1.0e6),
            "shed_ml": float(c[-1, 0, 2] * 1.0e6),
            "tip_ml": float(c[-1, 0, 17] * 1.0e6),
            "min_section_mm2": float(section[-1].min() * 1.0e6),
            "return_load_N": float(f[-1, 14]),
            "speed_ratio": speed_ratio,
            "torque_ratio": torque_ratio,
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
