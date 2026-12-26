"""Offline contact and trajectory audit for recorded yarn episodes."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .drive import role
from .env import FIRST
from .model import DEST, FPS, TOP, H, N, W, build


def contact_map(model, q, v):
    """Reconstruct pre-integration collisions of world zero at the saved ticks."""
    d = mj.MjData(model)
    roles = np.array([role(model.geom(i).name) for i in range(model.ngeom)])
    digits = np.zeros((len(q), 4, 5), bool)
    desk = np.zeros((len(q), 4), bool)
    for t, (pose, speed) in enumerate(zip(q, v, strict=True)):
        d.qpos[:] = pose
        mj.mj_integratePos(model, d.qpos, speed, -model.opt.timestep)
        mj.mj_fwdPosition(model, d)
        for a, b in roles[d.contact.geom]:
            x, y = sorted((a, b))
            if 20 <= y < 24:
                if 0 <= x < 10 and x // 5 == (y - 20) % 2:
                    digits[t, y - 20, x % 5] = True
                if x == 11:
                    desk[t, y - 20] = True
    return digits, desk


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
    model, _, speed = build(1 / p["hz"], p["stiffness"])
    q, v = data["q"], data["v"].astype(float)
    assert len(q) == report["frames"] and report["fps"] == FPS
    assert hist["success"].shape == (len(q), report["worlds"])
    np.testing.assert_array_equal(hist["success"][-1], report["completion"])
    np.testing.assert_array_equal(hist["load"][:, 0], data["load"])
    f = data["load"]
    b = q[:, FIRST:].reshape(len(q), 4, -1)
    bag = q[:, N : N + 7]
    local = Rotation.from_quat(bag[:, [4, 5, 6, 3]]).inv().as_matrix()
    pos = np.einsum("tij,tkj->tki", local, b[:, :, :3] - bag[:, None, :3])
    err = np.linalg.norm(b[:, :, :3] - DEST, axis=2)
    np.testing.assert_allclose(err, hist["error"][:, 0], atol=1.0e-6)
    np.testing.assert_allclose(
        b[:, :, 7:9].sum(2), hist["squeeze_m"][:, 0], atol=1.0e-6
    )
    digits, desk = contact_map(model, q, v)
    forces = f[:, :20].reshape(len(q), 4, 5)
    active = forces > np.array([0.15, 0.12, 0.12, 0.12, 0.12])
    missing = np.argwhere(active & ~digits)
    if len(missing):
        raise ValueError(
            f"{path.name}: {len(missing)} unsupported finger loads at {missing[:5]}"
        )
    opposed = active[:, :, 0] & (active[:, :, 1:].sum(2) >= 2)
    inside = (abs(pos[:, :, 0]) < W) & (abs(pos[:, :, 1]) < H)
    supported = opposed & (pos[:, :, 2] > TOP + 0.032) & (f[:, 20:24] > 0.15)
    above = np.logical_or.accumulate(inside & supported, axis=0)
    together = np.logical_or.accumulate(
        (above & supported).reshape(len(q), 2, 2).all(2), axis=0
    )
    crossed = np.logical_or.accumulate(
        above & supported & (pos[:, :, 1] > H + 0.035), axis=0
    )
    placed = (err < 0.023) & (f[:, 28:32] > 0.25) & (b[:, :, 2] < 0.031)
    assert not (placed & ~desk).any()
    for k, check in {
        "held": opposed,
        "lifted": above,
        "together": together,
        "carried": crossed,
        "placed": placed,
    }.items():
        np.testing.assert_array_equal(check, hist[k][:, 0], err_msg=k)
    passes = hist["success"][-1]
    if passes.any():
        assert hist["legal"][:, passes].all()
        for key in ("still", "placed", "together", "carried", "released"):
            assert hist[key][-8:, passes].all()
    speed_fraction = float((abs(v[:, :N]) / speed).max())
    torque_fraction = float(
        (abs(data["effort"]) / model.actuator_ctrlrange[:, 1]).max()
    )
    if passes[0]:
        assert speed_fraction <= 1.00001 and torque_fraction <= 1.00001
    return {
        "worlds": len(passes),
        "completed": int(passes.sum()),
        "failed": np.flatnonzero(~passes).tolist(),
        "worst_error_mm": float(hist["error"][-1].max() * 1000),
        "worst_compression_mm": float(hist["squeeze_m"].max() * 1000),
        "peak": dict(
            zip(
                report["peak_fields"],
                np.max(report["peak"], axis=0).tolist(),
                strict=True,
            )
        ),
        "world_zero": {
            "confirmed_digit_samples": int(active.sum()),
            "opposing_grasp_frames": opposed.sum(0).tolist(),
            "simultaneous_frames": supported.reshape(len(q), 2, 2)
            .all(2)
            .sum(0)
            .tolist(),
            "final_placed": placed[-1].tolist(),
            "inside_final": (inside[-1] & (pos[-1, :, 2] < TOP)).tolist(),
            "crossed": crossed[-1].tolist(),
            "final_error_mm": (1000 * err[-1]).tolist(),
            "peak_height_mm": (1000 * b[:, :, 2].max(0)).tolist(),
            "max_compression_mm": (1000 * b[:, :, 7:9].sum(2).max(0)).tolist(),
            "speed_fraction": speed_fraction,
            "torque_fraction": torque_fraction,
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
