"""Check the contact sequence independently of the command timeline."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .scene import END, REST, TIP, N


def evaluate(record):
    q = record["qpos"]
    data = record["contacts"]
    if (
        q.shape != (round(100 * END), 72 + N * 3)
        or data.shape != (len(q), 18)
        or not np.isfinite(q).all()
        or not np.isfinite(data).all()
    ):
        raise ValueError("Incomplete motion or contact record")
    xyz = q[:, 72:].reshape(len(q), N, 3) + record["origin"]
    lengths = np.linalg.norm(xyz - np.roll(xyz, 1, axis=1), axis=-1).sum(1)
    pens = q[:, 58:72].reshape(len(q), 2, 7)
    behind = []
    clear = []
    for pen in pens.transpose(1, 0, 2):
        rotation = Rotation.from_quat(pen[:, 3:], scalar_first=True).as_matrix()
        local = (xyz - pen[:, None, :3]) @ rotation
        a = local[20, :, 1:]
        b = np.roll(a, 1, axis=0)
        turn = np.arctan2(
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)
        ).sum() / (2 * np.pi)
        behind.append(abs(turn) > 0.95 and local[20, :, 0].max() < TIP)
        clear.append(local[:, :, 0].min(axis=1) > TIP)
    pen_grip = (data[:, 12:14] > 0.02).all(1)
    band_grip = (data[:, 8:10] > 0.05).all(1)
    free = (data[:, 11] + data[:, 14]) < 0.002
    held = pen_grip & free & (pens[:, :, 2].min(1) > 0.08)
    pulling = held & band_grip & (data[:, 10] > 0.01) & (lengths > lengths[20] + 0.025)
    separate = held & band_grip & (data[:, 10] < 0.001) & np.all(clear, axis=0)
    transitions = np.diff(np.r_[0, separate, 0])
    runs = np.flatnonzero(transitions == -1) - np.flatnonzero(transitions == 1)
    held_samples = int(runs.max(initial=0))
    end = data[-25:]
    times = data[:, 0]
    checks = {
        "wrapped_on_table": bool(
            all(behind)
            and data[20, 14] > 0.01
            and data[20, 10] > 0.01
            and not (data[20, [8, 9, 12, 13, 15]] > 0.001).any()
        ),
        "lift": bool(held.sum() >= 120),
        "pulled": bool(pulling.sum() >= 15),
        "removed_in_hand": bool(
            held_samples >= 25
            and pulling.any()
            and times[separate][0] > times[pulling][0]
        ),
        "recoil": bool(
            abs(lengths[-1] - REST) < 0.003 and lengths.max() - lengths[-1] > 0.06
        ),
        "set_down": bool(
            end[:, [8, 9, 10, 12, 13, 15]].max() < 0.001
            and end[:, 14].min() > 0.4
            and end[:, 11].min() > 0.005
            and np.all(np.array(clear)[:, -25:])
            and xyz[-25:, :, 2].max() < 0.006
            and pens[-25:, :, 2].max() < 0.016
        ),
        "no_arm_collision": bool(data[:, 16].max() < 0.001),
    }
    return {
        "success": all(checks.values()),
        "checks": checks,
        "initial_mm": float(1000 * lengths[20]),
        "peak_mm": float(1000 * lengths.max()),
        "settled_mm": float(1000 * lengths[-1]),
        "held_clear_s": held_samples / 100,
        "last_pen_contact_s": float(times[data[:, 10] > 0.01].max(initial=0)),
        "last_band_grip_s": float(times[band_grip].max(initial=0)),
        "wrist_correction_mm": float(record["correction"] * 1000),
        "depth_mm": float(record["depth"] * 1000),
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
        raise SystemExit("Unexpected outcome for band removal")


if __name__ == "__main__":
    main()
