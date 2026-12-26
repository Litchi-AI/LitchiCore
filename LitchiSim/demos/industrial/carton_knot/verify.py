"""Independent recording checks for the default demonstration and controls."""

import argparse
import json
from pathlib import Path

import numpy as np


def arc_integral(q):
    """Solid angle swept by all pairs of segments in the two open ends."""
    q = q.astype(np.float64)
    r = q[:, :42, None] - q[:, None, 86:]
    r /= np.linalg.norm(r, axis=-1, keepdims=True)

    def angle(a, b, c):
        return np.arctan2(
            (np.cross(a, b) * c).sum(-1), 1 + ((a * b) + (b * c) + (c * a)).sum(-1)
        )

    a, b, c, d = r[:, :-1, :-1], r[:, 1:, :-1], r[:, 1:, 1:], r[:, :-1, 1:]
    return (angle(a, b, c) + angle(c, d, a)).sum((1, 2)) / (2 * np.pi)


def verify(directory, case="lift"):
    with np.load(Path(directory) / "states.npz") as recording:
        r = dict(recording)
    q, b, l = r["rope"], r["box"], r["sensors"]
    axes = b[:, 3:12].reshape(-1, 3, 3)
    clearance = (
        b[:, 2] - np.abs(axes[:, :, 2]) @ np.array([0.226, 0.302, 0.059]) - 0.025
    )
    mass = r["material"][0, 2]
    turns = np.concatenate([arc_integral(chunk) for chunk in np.array_split(q, 24)])
    np.testing.assert_allclose(turns, r["turns"], atol=1.0e-5)
    np.testing.assert_allclose(clearance, r["clearance"], atol=1.0e-6)
    np.testing.assert_allclose(
        axes @ axes.transpose(0, 2, 1),
        np.broadcast_to(np.eye(3), axes.shape),
        atol=2.0e-5,
    )
    hold = slice(-50, None)
    loads = -l[:, [2, 5]]
    both = (
        (r["grip"] > 0.5).all(axis=1)
        & (l[:, 12:14] > 0.5).all(axis=1)
        & (loads > 0.20 * mass * 9.81).all(axis=1)
    )
    if "bimanual" not in r:
        raise ValueError(
            "Record the two-handed lift with the current carton-knot runner"
        )
    np.testing.assert_array_equal(both, r["bimanual"])
    up = (clearance > 0.05) & (l[:, 6] < 0.01)
    checks = {
        "finite": all(np.isfinite(v).all() for v in r.values()),
        "valid": r["legal"].all(),
        "starts_open": abs(turns[0]) < 0.5 and l[0, 8] == 0,
        "separation": l[-1, 10] < 0.001,
        "extension": l[-1, 11] < 0.10,
    }
    if case == "skip":
        checks.update(
            no_lift=not up.any(),
            no_knot=abs(turns[-1]) < 0.5,
            rejected=not r["success"].any(),
        )
    else:
        checks.update(
            picks_twice=all(
                l[i, 13] < 0.05 and l[j, 13] > 0.5 for i, j in ((106, 210), (318, 408))
            ),
            crossed=abs(turns[473]) > 1.25,
            lifted_together=(up & both).any(),
        )
        if case == "drop":
            checks.update(
                falls=b[:, 2].max() - b[-1, 2] > 0.15,
                on_bench=abs(clearance[-1]) < 0.002 and l[-1, 6] > 1.0,
                both_open=l[-1, 12:14].max() < 0.05,
                rejected=not r["success"][-1],
            )
        elif case == "lift":
            checks.update(
                shared_load=both[hold].all(),
                sustained=up[hold].all() and (np.abs(turns[hold]) > 1.25).all(),
                weight=abs(l[hold, 7].mean() - mass * 9.81) < 0.1 * mass * 9.81,
                accepted=r["success"][-1],
            )
        else:
            raise ValueError(case)
    result = {
        "case": case,
        "checks": {k: bool(v) for k, v in checks.items()},
        "airborne_s": float(up.sum() / 25.0),
        "min_last_2s_m": float(clearance[hold].min()),
        "max_clearance_m": float(clearance.max()),
        "turns": turns[[0, 231, 473, -1]].tolist(),
        "load_N": float(mass * 9.81),
        "mean_support_last_2s_N": float(l[hold, 6].mean()),
        "mean_cord_last_2s_N": float(l[hold, 7].mean()),
        "mean_left_load_last_2s_N": float(loads[hold, 0].mean()),
        "mean_right_load_last_2s_N": float(loads[hold, 1].mean()),
        "bimanual_airborne_s": float((both & up).sum() / 25.0),
        "peak_overlap_mm": float(l[-1, 10] * 1.0e3),
        "peak_extension_fraction": float(l[-1, 11]),
    }
    if not all(checks.values()):
        raise ValueError(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--case", choices=("lift", "skip", "drop"), default="lift")
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.case), indent=2))
