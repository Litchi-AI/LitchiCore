"""Independent trajectory and two-hand load checks for the offline reference."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .station import ANGLES, CENTER, DURATION, RADIUS


def contour(stock, planes):
    """Intersect each measured fracture plane with the remaining solid.

    On the mid-thickness slice, reduce the resulting line against *all*
    final hull planes. A missed corner or a later bite that removes a whole
    preceding edge breaks the chain, even if the number of closures is right.
    """
    hull = ConvexHull(stock).equations
    z = -0.008
    segments = []
    for plane in planes:
        n = plane[:2]
        # Count only a supporting face of the surviving solid. A plane
        # through its interior would otherwise produce a plausible chord.
        signed = stock @ plane[:3] - plane[3]
        if (
            n @ n < 1.0e-12
            or signed.max() > 1.0e-7
            or np.count_nonzero(abs(signed) < 1.0e-7) < 3
        ):
            continue
        start = (plane[3] - z * plane[2]) * n / (n @ n)
        direction = np.array([-n[1], n[0]]) / np.linalg.norm(n)
        slope = hull[:, :2] @ direction
        offset = hull[:, :2] @ start + hull[:, 2] * z + hull[:, 3]
        parallel = abs(slope) < 1.0e-8
        if np.any(offset[parallel] > 1.0e-7):
            continue
        lo = np.max(-offset[slope < -1.0e-8] / slope[slope < -1.0e-8])
        hi = np.min(-offset[slope > 1.0e-8] / slope[slope > 1.0e-8])
        if hi - lo > 0.001:
            segments.append(start + np.outer([hi, lo], direction))
    arc = np.array(segments).reshape(-1, 2, 2)
    lengths = np.linalg.norm(arc[:, 1] - arc[:, 0], axis=1)
    gaps = np.linalg.norm(arc[1:, 0] - arc[:-1, 1], axis=1)
    angles = np.rad2deg(np.unwrap(np.arctan2(planes[:, 1], planes[:, 0])))
    distance = np.linalg.norm(arc - CENTER[:2], axis=-1)
    return {
        "retained_edges": len(arc),
        "joined": bool(len(arc) == len(planes) > 1 and gaps.max() < 0.0002),
        "edge_lengths_mm": (lengths * 1000).tolist(),
        "arc_length_mm": lengths.sum() * 1000,
        "cut_angles_deg": angles.tolist(),
        "max_vertex_error_mm": np.abs(distance - RADIUS).max(initial=0.0) * 1000,
    }


def evaluate(record):
    frames = record["qpos"]
    t = record["times"]
    contacts = record["metrics"]
    events = record["events"]
    planes = record["planes"]
    heights = record["heights"]
    count = len(events)
    if (
        not all(
            np.isfinite(x).all() for x in (frames, t, contacts, events, planes, heights)
        )
        or len(t) != round(DURATION * 50)
        or not np.allclose(t, np.arange(len(t)) / 50)
        or contacts.shape != (round(DURATION * 100), 8)
        or not np.allclose(contacts[:, 0], np.arange(1, len(contacts) + 1) / 100)
        or planes.shape != (count, 4)
        or heights.shape != (len(contacts), count)
    ):
        raise ValueError("Invalid or incomplete state or contact history")
    grip = contacts[:, 1:5]
    support = contacts[:, 5:8]
    airborne = (grip.min(1) > 0.02) & (support[:, :2].max(1) < 0.01)
    settled = contacts[:, 0] > t[-1] - 0.2
    foam = record["retained"]
    path = contour(foam, planes)
    reach = record["initial"][:, 0].max() - foam[:, 0].max()
    normal_z = 1.0 - 2.0 * (frames[:, 70] ** 2 + frames[:, 71] ** 2)
    moved = np.ptp(frames[:, 68]) > 0.10 and np.ptp(frames[:, 60]) > 0.10
    loads = (events[:, 2] >= events[:, 1] * record["strength_pa"]) & (events[:, 3] > 0)
    held = all(airborne[np.argmin(abs(contacts[:, 0] - when))] for when in events[:, 0])
    # Require a physical reopening of the jaws between consecutive cuts.
    reopen = all(
        frames[(t > a) & (t < b), 65].min(initial=1.0) < 0.055
        for a, b in zip(events[:-1, 0], events[1:, 0])
    )
    angles = path["cut_angles_deg"]
    return {
        "starts_on_table": bool(
            grip[0].max() < 0.01 and support[:30, :2].max(0).min() > 0.01
        ),
        "both_held_clear": bool(moved and airborne.sum() > 100),
        "turned": bool(normal_z.min() < np.cos(np.deg2rad(40))),
        "cut_in_hands": bool(count == len(ANGLES) and held and loads.all() and reopen),
        "continuous_edge": bool(
            path["joined"]
            and path["arc_length_mm"] > 70
            and path["max_vertex_error_mm"] < 6
            and np.all(np.diff(angles) < -5.0)
            and angles[0] - angles[-1] > 60
        ),
        "toe_within_size": bool(0.005 <= reach <= 0.010),
        "offcuts_fell": bool(
            count
            and np.all(heights.max(0) - heights[-1] > 0.15)
            and heights[-1].max() < 0.012
            and support[settled, 2].max() > 0
        ),
        "released_on_bench": bool(
            grip[settled].max() < 0.01
            and support[settled, :2].mean(0).min() > 0.05
            and np.ptp(frames[-10:, [60, 68]], axis=0).max() < 0.001
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expect-failure", action="store_true")
    args = parser.parse_args(argv)
    with np.load(args.folder / "record.npz") as data:
        checks = evaluate(data)
    print(json.dumps(checks, indent=2))
    if all(checks.values()) == args.expect_failure:
        raise SystemExit("Unexpected outcome")


if __name__ == "__main__":
    main()
