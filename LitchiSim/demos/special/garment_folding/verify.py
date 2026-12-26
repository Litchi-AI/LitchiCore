"""Independent offline audit of the recorded lane. Requires libigl with CGAL."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from litchisim.engine.robot import panda_grasp as hand

from .arms import PAD, REACH, build


def wrap_fraction(x, fabric, card):
    """Fraction of card vertices between two garment surfaces along gravity."""
    a, b, c = x[fabric].transpose(1, 0, 2)
    e = b - a
    f = c - a
    det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=np.abs(det) > 1.0e-12)
    total = 0
    for p in np.array_split(card, 8):
        dx, dy = (p[:, None, :2] - a[None, :, :2]).transpose(2, 0, 1)
        s = (f[:, 1] * dx - f[:, 0] * dy) * inv
        t = (e[:, 0] * dy - e[:, 1] * dx) * inv
        hits = (s >= 0) & (t >= 0) & (s + t <= 1) & (inv != 0)
        z = a[:, 2] + s * e[:, 2] + t * f[:, 2] - p[:, 2:3]
        total += np.count_nonzero((hits & (z > 0)).any(1) & (hits & (z < 0)).any(1))
    return total / len(card)


def insert_checks(data, f):
    shirt = len(data["uv"])
    fabric = f[data["panel"] < 3]
    held = data["x"][-10:].astype(np.float64)
    wraps = [wrap_fraction(x, fabric, x[shirt:]) for x in held]
    return {
        "minimum_final_wrapped_fraction": min(wraps),
        "card_points": len(held[0]) - shirt,
        "insert_pass": bool(min(wraps) >= 0.95),
    }


def audit(path: Path) -> dict:
    try:
        from igl.copyleft.cgal import remesh_self_intersections
    except ImportError as exc:
        raise RuntimeError(
            "Install libigl with CGAL to check recorded surfaces"
        ) from exc
    meta = json.loads((path / "episode.json").read_text())
    with np.load(path / "states.npz", allow_pickle=False) as recording:
        data = dict(recording)
    hz = meta["arm_hz"]
    insert = bool(np.any(data["panel"] == 3))
    dex = data["q"].shape[1] > 14
    m, _, _ = build(1.0 / hz, insert=insert, dex=dex)
    allowed = hand.classify(m)
    d = mj.MjData(m)
    f = data["faces"].astype(np.int64)
    if len(data["x"]) != meta["frames"] or not all(
        np.isfinite(a).all() for a in data.values()
    ):
        raise ValueError("Incomplete or non-finite recording")
    edges = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)), axis=0)

    def lengths(p):
        return np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)

    rest = lengths(data["rest"])
    strain, crossed, total = [], [], 0
    peak_overlap = max_error = 0.0
    contacts = 0
    hardware = 0.0
    for k, pose in enumerate(data["x"]):
        x = pose.astype(np.float64)
        pairs = remesh_self_intersections(x, f, detect_only=True)[2]
        if len(pairs):
            total += len(pairs)
            crossed.append(k)
        strain.append(lengths(x) / rest - 1.0)
        hand.coupled_pose(m, d, data["q"][k], data["v"][k])
        contacts += sum(allowed[i, j] == 0 for i, j in d.contact.geom)
        max_error = max(
            max_error, np.linalg.norm(d.site_xpos - data["p"][k], axis=1).max()
        )
        for j in range(2):
            rel = (x - d.site_xpos[j]) @ d.site_xmat[j].reshape(3, 3)
            hh = 0.012 if insert else 0.0245
            dist = abs(rel + [0.0, 0.0, hh]) - [0.017, PAD if insert else 0.043, hh]
            if dex:
                for name in (f"neck{j}", f"strut{j}"):
                    idx = m.geom(name).id
                    loc = (x - d.geom_xpos[idx]) @ d.geom_xmat[idx].reshape(3, 3)
                    half = m.geom_size[idx]
                    gap = (
                        np.maximum(
                            np.linalg.norm(loc[:, :2], axis=1) - half[0],
                            abs(loc[:, 2]) - half[1],
                        )
                        if name.startswith("neck")
                        else (abs(loc) - half).max(1)
                    )
                    hardware = max(hardware, -gap.min())
            elif insert:
                y = (1 - 2 * j) * REACH
                shaft = abs(rel - [0.0, y / 2, -0.021]) - [0.012, REACH / 2, 0.006]
                disk = np.maximum(
                    np.linalg.norm(rel[:, :2] - [0.0, y], axis=1) - 0.033,
                    abs(rel[:, 2] + 0.077) - 0.050,
                )
                hardware = max(hardware, -disk.min(), -shaft.max(1).min())
            peak_overlap = max(peak_overlap, -dist.max(1).min())

    strain = np.array(strain)
    task = bool(meta["final"]["success"][0])
    lowest = float(data["x"][:, :, 2].min())
    extra = insert_checks(data, f) if insert else {}
    return {
        **extra,
        "peak_bracket_overlap_m": float(hardware),
        "frames": len(strain),
        "lane": 0,
        "task_geometry": task,
        "recorded_checks_pass": bool(
            task
            and extra.get("insert_pass", True)
            and hardware < 0.001
            and not crossed
            and contacts == 0
            and max_error < 1.0e-5
            and peak_overlap < 0.001
            and lowest > -0.0001
        ),
        "crossed_frames": crossed,
        "intersection_pairs": total,
        "peak_sole_vertex_overlap_m": float(peak_overlap),
        "lowest_vertex_m": lowest,
        "peak_forward_kinematics_error_m": float(max_error),
        "rigid_contacts_at_samples": int(contacts),
        "max_edge_strain": float(strain.max()),
        "min_edge_strain": float(strain.min()),
        "p99_absolute_edge_strain": float(np.percentile(abs(strain), 99)),
        "peak_head_force_N": float(np.linalg.norm(data["w"][:, :, :3], axis=-1).max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    report = audit(parser.parse_args().recording)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["recorded_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
