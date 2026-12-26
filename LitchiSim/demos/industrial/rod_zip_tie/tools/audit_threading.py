from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demos.industrial.rod_zip_tie.storyboard import RodZipTieStoryboard


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit rod_zip_tie gripper endpoint grasping and lock pass-through.")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--plot", type=Path, default=None)
    p.add_argument("--plot-time", type=float, default=None)
    p.add_argument("--gripper-tol", type=float, default=0.004)
    p.add_argument("--slot-radial-tol", type=float, default=0.0045)
    p.add_argument("--slot-polyline-tol", type=float, default=0.006)
    p.add_argument("--pass-margin", type=float, default=-0.001)
    return p.parse_args()


def _point_polyline_distance(points: np.ndarray, target: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float64)
    q = np.asarray(target, dtype=np.float64)
    a = pts[:-1]
    b = pts[1:]
    ab = b - a
    den = np.sum(ab * ab, axis=1)
    u = np.clip(np.sum((q - a) * ab, axis=1) / np.maximum(den, 1.0e-12), 0.0, 1.0)
    proj = a + u[:, None] * ab
    return float(np.min(np.linalg.norm(proj - q, axis=1)))


def _slot_metrics(entry: np.ndarray, throat: np.ndarray, pull: np.ndarray, tail: np.ndarray) -> dict[str, float]:
    entry = np.asarray(entry, dtype=np.float64)
    throat = np.asarray(throat, dtype=np.float64)
    pull = np.asarray(pull, dtype=np.float64)
    tail = np.asarray(tail, dtype=np.float64)
    axis = pull - throat
    axis_len = float(np.linalg.norm(axis))
    if axis_len <= 1.0e-12:
        axis = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        axis = axis / axis_len
    entry_progress = float(np.dot(entry - throat, axis))
    pull_progress = float(np.dot(pull - throat, axis))
    tail_progress = float(np.dot(tail - throat, axis))
    closest = throat + axis * tail_progress
    return {
        "entry_progress": entry_progress,
        "pull_progress": pull_progress,
        "tail_progress": tail_progress,
        "tail_pass_margin": tail_progress - pull_progress,
        "tail_radial": float(np.linalg.norm(tail - closest)),
        "axis_length": axis_len,
    }


def _check(name: str, value: float, limit: float, passed: bool, time: float, detail: str) -> dict[str, Any]:
    return {
        "name": name,
        "value": float(value),
        "limit": float(limit),
        "passed": bool(passed),
        "time": float(time),
        "detail": detail,
    }


def _plot_overlay(path: Path, source: RodZipTieStoryboard, cache: np.lib.npyio.NpzFile, frame_idx: int, meta: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = cache["times"].astype(np.float64)
    rods = cache["rods"].astype(np.float64)
    zip_points = cache["zip_points"].astype(np.float64)
    rigid_pos = cache["rigid_pos"].astype(np.float64) if "rigid_pos" in cache.files else None
    rigid_names = list(meta.get("rigid_names", []))
    t = float(times[frame_idx])
    frame = source.frame(t)
    drivers = source.drivers_at(t, frame.tighten)
    entry, throat, pull = source.lock_points_at(zip_points[frame_idx, 0], t)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(f"rod_zip_tie threading audit t={t:.2f}s")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    for rod in rods[frame_idx]:
        ax.plot(rod[:, 0], rod[:, 1], rod[:, 2], color="0.50", linewidth=1.2, alpha=0.7)
    pts = zip_points[frame_idx]
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#ffb000", linewidth=2.6, label="zip centerline")
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=7, color="#ffcf55", alpha=0.75)
    ax.scatter(*pts[0], s=70, color="#1f77b4", label="zip head endpoint")
    ax.scatter(*pts[-1], s=70, color="#d62728", label="zip tail endpoint")

    a_grasp = np.asarray(drivers["a_grasp"], dtype=np.float64)
    b_grasp = np.asarray(drivers["b_grasp"], dtype=np.float64)
    ax.scatter(*a_grasp, marker="x", s=90, color="#1f77b4", label="A gripper grasp target")
    ax.scatter(*b_grasp, marker="x", s=90, color="#d62728", label="B gripper grasp target")

    if rigid_pos is not None and rigid_names:
        for name, color in [("a_palm", "#4b86e8"), ("a_finger_left", "#4b86e8"), ("a_finger_right", "#4b86e8"), ("b_palm", "#e06666"), ("b_finger_left", "#e06666"), ("b_finger_right", "#e06666")]:
            if name in rigid_names:
                p = rigid_pos[frame_idx, rigid_names.index(name)]
                ax.scatter(*p, s=35, color=color, alpha=0.75)
                ax.text(p[0], p[1], p[2], name, fontsize=7, color=color)

    entry = np.asarray(entry, dtype=np.float64)
    throat = np.asarray(throat, dtype=np.float64)
    pull = np.asarray(pull, dtype=np.float64)
    ax.plot([entry[0], throat[0], pull[0]], [entry[1], throat[1], pull[1]], [entry[2], throat[2], pull[2]], color="#8a2be2", linewidth=2.0, label="lock hole axis")
    ax.scatter(*entry, s=60, color="#2ca02c", label="lock entry")
    ax.scatter(*throat, s=60, color="#8a2be2", label="lock throat")
    ax.scatter(*pull, s=60, color="#17becf", label="lock pull side")

    all_pts = np.vstack([pts, rods[frame_idx].reshape(-1, 3), entry[None, :], throat[None, :], pull[None, :], a_grasp[None, :], b_grasp[None, :]])
    center = all_pts.mean(axis=0)
    radius = float(np.max(np.linalg.norm(all_pts - center[None, :], axis=1)))
    radius = max(radius, 0.10)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(max(0.0, center[2] - 0.55 * radius), center[2] + 0.75 * radius)
    ax.view_init(elev=24, azim=-54)
    ax.legend(loc="upper left", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    cache = np.load(args.cache, allow_pickle=False)
    meta = json.loads(str(cache["meta"]))
    cfg = meta["config"]
    source = RodZipTieStoryboard(cfg)
    times = cache["times"].astype(np.float64)
    zip_points = cache["zip_points"].astype(np.float64)
    phases = cache["phases"]
    tt = cfg["timeline"]

    rows: list[dict[str, Any]] = []
    a_errors = []
    b_errors = []
    after_feed = []
    for i, t in enumerate(times):
        frame = source.frame(float(t))
        drivers = source.drivers_at(float(t), frame.tighten)
        head = zip_points[i, 0]
        tail = zip_points[i, -1]
        entry, throat, pull = source.lock_points_at(head, float(t))
        metrics = _slot_metrics(entry, throat, pull, tail)
        row = {
            "frame": int(i),
            "time": float(t),
            "phase": str(phases[i]),
            "a_gripper_error": float(np.linalg.norm(np.asarray(drivers["a_grasp"], dtype=np.float64) - head)),
            "b_gripper_error": float(np.linalg.norm(np.asarray(drivers["b_grasp"], dtype=np.float64) - tail)),
            "entry_distance": _point_polyline_distance(zip_points[i], entry),
            "throat_distance": _point_polyline_distance(zip_points[i], throat),
            "pull_distance": _point_polyline_distance(zip_points[i], pull),
            **metrics,
        }
        rows.append(row)
        if float(t) >= float(tt["a_grasp_end"]):
            a_errors.append(row)
        if float(t) >= float(tt["b_grasp_end"]):
            b_errors.append(row)
        if float(t) >= float(tt["feed_lock_end"]):
            after_feed.append(row)

    def max_row(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        return max(rows, key=lambda r: float(r[key])) if rows else {"time": 0.0, key: 0.0}

    def min_row(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        return min(rows, key=lambda r: float(r[key])) if rows else {"time": 0.0, key: 0.0}

    max_slot_distance_row = max(after_feed, key=lambda r: max(float(r["entry_distance"]), float(r["throat_distance"]), float(r["pull_distance"])))
    max_slot_distance = max(float(max_slot_distance_row["entry_distance"]), float(max_slot_distance_row["throat_distance"]), float(max_slot_distance_row["pull_distance"]))
    a_row = max_row(a_errors, "a_gripper_error")
    b_row = max_row(b_errors, "b_gripper_error")
    radial_row = max_row(after_feed, "tail_radial")
    pass_row = min_row(after_feed, "tail_pass_margin")

    checks = [
        _check("a_gripper_grasps_head_endpoint", a_row["a_gripper_error"], args.gripper_tol, float(a_row["a_gripper_error"]) <= args.gripper_tol, a_row["time"], "A grasp target to zip head"),
        _check("b_gripper_grasps_tail_endpoint", b_row["b_gripper_error"], args.gripper_tol, float(b_row["b_gripper_error"]) <= args.gripper_tol, b_row["time"], "B grasp target to zip tail"),
        _check("tail_radial_after_lock_feed", radial_row["tail_radial"], args.slot_radial_tol, float(radial_row["tail_radial"]) <= args.slot_radial_tol, radial_row["time"], "tail tip to lock axis after feed"),
        _check("tail_progress_passes_pull_side", pass_row["tail_pass_margin"], args.pass_margin, float(pass_row["tail_pass_margin"]) >= args.pass_margin, pass_row["time"], "tail progress minus pull progress after feed"),
        _check("centerline_visits_entry_throat_pull", max_slot_distance, args.slot_polyline_tol, max_slot_distance <= args.slot_polyline_tol, max_slot_distance_row["time"], "polyline distance to lock controls after feed"),
    ]
    payload = {
        "cache": str(args.cache),
        "frames": int(len(times)),
        "checks": checks,
        "summary": {
            "max_a_gripper_error": float(a_row["a_gripper_error"]),
            "max_b_gripper_error": float(b_row["b_gripper_error"]),
            "max_tail_radial_after_feed": float(radial_row["tail_radial"]),
            "min_tail_pass_margin_after_feed": float(pass_row["tail_pass_margin"]),
            "max_slot_control_polyline_distance_after_feed": float(max_slot_distance),
        },
        "events": {
            "a_gripper_error": a_row,
            "b_gripper_error": b_row,
            "tail_radial": radial_row,
            "tail_pass_margin": pass_row,
            "slot_distance": max_slot_distance_row,
        },
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    if args.plot is not None:
        plot_time = float(args.plot_time) if args.plot_time is not None else float(tt["feed_lock_end"])
        frame_idx = int(np.argmin(np.abs(times - plot_time)))
        _plot_overlay(args.plot, source, cache, frame_idx, meta)
        payload["plot"] = str(args.plot)

    print(f"cache={args.cache}")
    for c in checks:
        status = "PASS" if c["passed"] else "FAIL"
        cmp = ">=" if c["name"] == "tail_progress_passes_pull_side" else "<="
        print(f"{status:4s} {c['name']:<36s} value={c['value']:.6f} {cmp} {c['limit']:.6f} at {c['time']:.3f}s {c['detail']}")
    if args.plot is not None:
        print(f"plot={args.plot}")
    if not all(c["passed"] for c in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
