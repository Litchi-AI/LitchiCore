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

from demos.industrial.rod_zip_tie.physics import RodZipTiePhysics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit visual-level rod_zip_tie clearances from an exported cache.")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--zip-visual-radius", type=float, default=None)
    parser.add_argument("--zip-samples-per-segment", type=int, default=5)
    parser.add_argument("--fail-on-penetration", action="store_true")
    return parser.parse_args()


def _segment_segment_distances(pa: np.ndarray, pb: np.ndarray, qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    u = pb - pa
    v = qb - qa
    w = pa[:, None, :] - qa[None, :, :]
    a = np.sum(u * u, axis=1)[:, None]
    b = np.sum(u[:, None, :] * v[None, :, :], axis=2)
    c = np.sum(v * v, axis=1)[None, :]
    d = np.sum(u[:, None, :] * w, axis=2)
    e = np.sum(v[None, :, :] * w, axis=2)
    denom = a * c - b * b
    small = 1.0e-12
    s = np.where(denom > small, (b * e - c * d) / np.maximum(denom, small), 0.0)
    t = np.where(denom > small, (a * e - b * d) / np.maximum(denom, small), e / np.maximum(c, small))
    s = np.clip(s, 0.0, 1.0)
    t = np.clip((b * s + e) / np.maximum(c, small), 0.0, 1.0)
    s = np.clip((b * t - d) / np.maximum(a, small), 0.0, 1.0)
    cp = pa[:, None, :] + s[:, :, None] * u[:, None, :]
    cq = qa[None, :, :] + t[:, :, None] * v[None, :, :]
    return np.linalg.norm(cp - cq, axis=2)


def _audit_zip_rods(times: np.ndarray, zip_points: np.ndarray, rods: np.ndarray, cfg: dict[str, Any], zip_radius: float) -> dict[str, Any]:
    rod_radius = float(cfg.get("rods", {}).get("radius", 0.006))
    threshold = rod_radius + zip_radius
    worst = {
        "clearance": float("inf"),
        "frame": None,
        "time": None,
        "distance": None,
        "zip_segment": None,
        "rod_index": None,
        "rod_segment": None,
    }
    for frame_idx, t in enumerate(times):
        z = np.asarray(zip_points[frame_idx], dtype=np.float64)
        r = np.asarray(rods[frame_idx], dtype=np.float64)
        if z.shape[0] < 2 or r.shape[1] < 2:
            continue
        za = z[:-1]
        zb = z[1:]
        ra = r[:, :-1, :].reshape(-1, 3)
        rb = r[:, 1:, :].reshape(-1, 3)
        dist = _segment_segment_distances(za, zb, ra, rb)
        flat_idx = int(np.argmin(dist))
        min_dist = float(dist.reshape(-1)[flat_idx])
        clearance = min_dist - threshold
        if clearance < float(worst["clearance"]):
            zip_seg, rod_flat = np.unravel_index(flat_idx, dist.shape)
            rod_seg_count = max(1, r.shape[1] - 1)
            worst.update({
                "clearance": float(clearance),
                "frame": int(frame_idx),
                "time": float(t),
                "distance": min_dist,
                "zip_segment": int(zip_seg),
                "rod_index": int(rod_flat // rod_seg_count),
                "rod_segment": int(rod_flat % rod_seg_count),
            })
    worst["threshold"] = float(threshold)
    return worst


def _zip_segment_samples(points: np.ndarray, samples_per_segment: int) -> np.ndarray:
    fractions = np.linspace(0.0, 1.0, max(1, int(samples_per_segment)) + 2, dtype=np.float64)
    samples = ((1.0 - fractions[None, :, None]) * points[:-1, None, :] + fractions[None, :, None] * points[1:, None, :])
    return samples.reshape(-1, 3)


def _audit_arm_zip(times: np.ndarray, zip_points: np.ndarray, cache: np.lib.npyio.NpzFile, cfg: dict[str, Any], zip_radius: float, samples_per_segment: int) -> dict[str, Any]:
    robots = cfg.get("arms", {})
    if not bool(robots.get("render_panda", True)):
        return {"skipped": True, "reason": "arms.render_panda is false"}
    if not all(f"robot_q__{name}" in cache.files for name in ("arm_a", "arm_b")):
        return {"skipped": True, "reason": "cache has no Panda robot_q arrays"}

    phys = RodZipTiePhysics(cfg)
    robot_q = {name: np.asarray(cache[f"robot_q__{name}"], dtype=np.float32) for name in ("arm_a", "arm_b")}
    finger_q = {name: np.asarray(cache[f"robot_finger_q__{name}"], dtype=np.float32) for name in ("arm_a", "arm_b")}
    worst = {
        "clearance": float("inf"),
        "frame": None,
        "time": None,
        "arm_link": None,
        "sample": None,
        "signed_distance_to_arm_obb": None,
    }
    for frame_idx, t in enumerate(times):
        z = np.asarray(zip_points[frame_idx], dtype=np.float64)
        if z.shape[0] < 2:
            continue
        samples = _zip_segment_samples(z, samples_per_segment)
        for tf, center, half, link in phys._arm_boxes_for_frame(robot_q, finger_q, frame_idx):
            r = tf[:3, :3].astype(np.float64)
            origin = tf[:3, 3].astype(np.float64)
            local = (samples - origin[None, :]) @ r
            rel = local - center.astype(np.float64)[None, :]
            delta = np.abs(rel) - half.astype(np.float64)[None, :]
            outside = np.linalg.norm(np.maximum(delta, 0.0), axis=1)
            inside = np.all(delta <= 0.0, axis=1)
            signed = outside.copy()
            if bool(np.any(inside)):
                signed[inside] = -np.min(half.astype(np.float64)[None, :] - np.abs(rel[inside]), axis=1)
            clearance = signed - zip_radius
            sample_idx = int(np.argmin(clearance))
            min_clearance = float(clearance[sample_idx])
            if min_clearance < float(worst["clearance"]):
                worst.update({
                    "clearance": min_clearance,
                    "frame": int(frame_idx),
                    "time": float(t),
                    "arm_link": str(link),
                    "sample": int(sample_idx),
                    "signed_distance_to_arm_obb": float(signed[sample_idx]),
                })
    worst["threshold"] = float(zip_radius)
    return worst


def main() -> None:
    args = _parse_args()
    cache = np.load(args.cache, allow_pickle=False)
    meta = json.loads(str(cache["meta"]))
    cfg = meta["config"]
    zip_radius = float(
        args.zip_visual_radius
        if args.zip_visual_radius is not None
        else cfg.get("zip_tie", {}).get("visual_clearance_radius", cfg.get("arms", {}).get("visual_zip_clearance_radius", 0.008))
    )
    times = np.asarray(cache["times"], dtype=np.float64)
    zip_points = np.asarray(cache["zip_points"], dtype=np.float64)
    rods = np.asarray(cache["rods"], dtype=np.float64)

    zip_rods = _audit_zip_rods(times, zip_points, rods, cfg, zip_radius)
    arm_zip = _audit_arm_zip(times, zip_points, cache, cfg, zip_radius, args.zip_samples_per_segment)
    passed = bool(zip_rods.get("clearance", 0.0) >= -1.0e-6 and arm_zip.get("clearance", 0.0) >= -1.0e-6)
    report = {
        "cache": str(args.cache),
        "zip_visual_radius": zip_radius,
        "passed": passed,
        "zip_rods": zip_rods,
        "arm_zip": arm_zip,
    }

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True))

    print(json.dumps(report, indent=2, sort_keys=True))
    if args.fail_on_penetration and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
