from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render a fast centerline-only preview from a zip cache.")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--view", default="iso", help="camera key from cache meta, or one of iso/side/top/front")
    p.add_argument("--fps", type=float, default=None)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--trail", type=int, default=18, help="number of previous frames to draw as a fading trail")
    p.add_argument("--stride", type=int, default=1, help="render every Nth cache frame")
    p.add_argument("--no-text", action="store_true")
    return p.parse_args()


def _as_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _load_meta(cache: np.lib.npyio.NpzFile) -> dict[str, Any]:
    if "meta" not in cache.files:
        return {}
    return json.loads(_as_text(cache["meta"]))


def _camera_from_meta(meta: dict[str, Any], view: str) -> tuple[np.ndarray, np.ndarray]:
    cameras = meta.get("cameras", {})
    if view in cameras:
        cam = cameras[view]
        return np.asarray(cam["eye"], dtype=np.float64), np.asarray(cam["target"], dtype=np.float64)
    defaults = {
        "iso": ([0.66, -0.62, 0.50], [0.03, 0.125, 0.17]),
        "side": ([0.56, -0.04, 0.30], [0.02, 0.110, 0.165]),
        "top": ([0.03, 0.12, 0.72], [0.03, 0.120, 0.165]),
        "front": ([0.03, -0.55, 0.18], [0.03, 0.120, 0.165]),
    }
    eye, target = defaults.get(view, defaults["iso"])
    return np.asarray(eye, dtype=np.float64), np.asarray(target, dtype=np.float64)


def _basis(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = target - eye
    forward /= max(float(np.linalg.norm(forward)), 1.0e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1.0e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right /= max(float(np.linalg.norm(right)), 1.0e-12)
    up = np.cross(right, forward)
    up /= max(float(np.linalg.norm(up)), 1.0e-12)
    return right, up, forward


def _project(points: np.ndarray, target: np.ndarray, right: np.ndarray, up: np.ndarray) -> np.ndarray:
    rel = points - target
    return np.stack((rel @ right, rel @ up), axis=-1)


def _depth(points: np.ndarray, eye: np.ndarray, forward: np.ndarray) -> np.ndarray:
    return (points - eye) @ forward


def _fit_transform(
    projected: np.ndarray,
    width: int,
    height: int,
    pad_fraction: float = 0.10,
) -> tuple[np.ndarray, float]:
    lo = projected.reshape(-1, 2).min(axis=0)
    hi = projected.reshape(-1, 2).max(axis=0)
    size = np.maximum(hi - lo, 1.0e-6)
    pad = size * float(pad_fraction)
    lo -= pad
    hi += pad
    size = hi - lo
    scale = min((width - 1) / size[0], (height - 1) / size[1])
    offset = np.array(
        [
            0.5 * (width - scale * (lo[0] + hi[0])),
            0.5 * (height + scale * (lo[1] + hi[1])),
        ],
        dtype=np.float64,
    )
    return offset, float(scale)


def _to_pixels(points_2d: np.ndarray, offset: np.ndarray, scale: float) -> np.ndarray:
    out = np.empty_like(points_2d, dtype=np.float64)
    out[..., 0] = points_2d[..., 0] * scale + offset[0]
    out[..., 1] = -points_2d[..., 1] * scale + offset[1]
    return np.round(out).astype(np.int32)


def _draw_polyline(img: np.ndarray, pts: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    if pts.shape[0] < 2:
        return
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, color, thickness, lineType=cv2.LINE_AA)


def _rod_colors(meta: dict[str, Any], count: int) -> list[tuple[int, int, int]]:
    raw = np.asarray(meta.get("rod_colors", []), dtype=np.float64)
    if raw.ndim == 2 and raw.shape[1] >= 3 and raw.shape[0] > 0:
        colors = raw[:, :3]
        if float(np.max(colors)) <= 1.0:
            colors = colors * 255.0
        return [tuple(int(v) for v in rgb[::-1]) for rgb in np.clip(colors, 0, 255)]
    fallback = [(128, 174, 214), (126, 194, 142), (214, 184, 108), (188, 138, 214), (114, 196, 212)]
    return fallback[: max(1, count)]


def _zip_segment_color(i: int, n: int) -> tuple[int, int, int]:
    u = i / max(1, n - 2)
    return (
        int(25 + 185 * u),
        int(218 - 78 * u),
        int(245 - 205 * u),
    )


def _draw_depth_sorted_scene(
    img: np.ndarray,
    zip_pts: np.ndarray,
    zip_depth: np.ndarray,
    rod_pts: np.ndarray | None,
    rod_depth: np.ndarray | None,
    rod_colors: list[tuple[int, int, int]],
    rod_outer_px: int,
    rod_inner_px: int,
) -> None:
    primitives: list[tuple[float, int, str, np.ndarray, np.ndarray, tuple[int, int, int]]] = []
    if rod_pts is not None and rod_depth is not None:
        for rod_idx, rod in enumerate(rod_pts):
            color = rod_colors[rod_idx % len(rod_colors)]
            for i in range(rod.shape[0] - 1):
                depth = float(0.5 * (rod_depth[rod_idx, i] + rod_depth[rod_idx, i + 1]))
                primitives.append((depth, 0, "rod", rod[i], rod[i + 1], color))

    n = len(zip_pts)
    for i in range(max(0, n - 1)):
        depth = float(0.5 * (zip_depth[i] + zip_depth[i + 1]))
        primitives.append((depth, 1, "zip", zip_pts[i], zip_pts[i + 1], _zip_segment_color(i, n)))

    primitives.sort(key=lambda item: (-item[0], item[1]))
    for _depth_value, _priority, kind, p0, p1, color in primitives:
        if kind == "rod":
            cv2.line(img, tuple(p0), tuple(p1), (40, 44, 48), rod_outer_px, lineType=cv2.LINE_AA)
            cv2.line(img, tuple(p0), tuple(p1), color, rod_inner_px, lineType=cv2.LINE_AA)
        else:
            cv2.line(img, tuple(p0), tuple(p1), color, 5, lineType=cv2.LINE_AA)
            cv2.line(img, tuple(p0), tuple(p1), (240, 244, 245), 1, lineType=cv2.LINE_AA)


def _draw_frame(
    zip_pixels: np.ndarray,
    zip_depths: np.ndarray,
    rod_pixels: np.ndarray | None,
    rod_depths: np.ndarray | None,
    rod_colors: list[tuple[int, int, int]],
    rod_outer_px: int,
    rod_inner_px: int,
    time_s: float,
    phase: str,
    idx: int,
    frame_count: int,
    width: int,
    height: int,
    trail: int,
    no_text: bool,
) -> np.ndarray:
    img = np.full((height, width, 3), (18, 20, 22), dtype=np.uint8)

    grid_color = (36, 39, 42)
    for x in range(0, width, 80):
        cv2.line(img, (x, 0), (x, height), grid_color, 1, lineType=cv2.LINE_AA)
    for y in range(0, height, 80):
        cv2.line(img, (0, y), (width, y), grid_color, 1, lineType=cv2.LINE_AA)

    start = max(0, idx - max(0, trail))
    if idx > start:
        denom = max(1, idx - start)
        for j in range(start, idx):
            a = (j - start + 1) / denom
            color = (
                int(30 + 42 * a),
                int(58 + 82 * a),
                int(70 + 80 * a),
            )
            _draw_polyline(img, zip_pixels[j], color, 2)

    _draw_depth_sorted_scene(
        img,
        zip_pixels[idx],
        zip_depths[idx],
        None if rod_pixels is None else rod_pixels[idx],
        None if rod_depths is None else rod_depths[idx],
        rod_colors,
        rod_outer_px,
        rod_inner_px,
    )

    pts = zip_pixels[idx]
    n = len(pts)
    if n:
        cv2.circle(img, tuple(pts[0]), 7, (44, 93, 250), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, tuple(pts[-1]), 7, (236, 183, 47), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, tuple(pts[0]), 9, (242, 244, 245), 1, lineType=cv2.LINE_AA)
        cv2.circle(img, tuple(pts[-1]), 9, (242, 244, 245), 1, lineType=cv2.LINE_AA)

    if not no_text:
        label = f"{time_s:5.2f}s  {phase}  frame {idx + 1}/{frame_count}"
        cv2.putText(img, label, (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 244, 245), 2, cv2.LINE_AA)
        cv2.putText(img, "head", (28, height - 56), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (44, 93, 250), 2, cv2.LINE_AA)
        cv2.putText(img, "tail", (28, height - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (236, 183, 47), 2, cv2.LINE_AA)
    return img


def _open_cv2_writer(out: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {out}")
    return writer


def _write_frames_h264(out: Path, fps: float, width: int, height: int, frames) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        writer = _open_cv2_writer(out, fps, width, height)
        for frame in frames:
            writer.write(frame)
        writer.release()
        return

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:g}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    finally:
        proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with status {ret}")


def main() -> None:
    args = _parse_args()
    cache = np.load(args.cache, allow_pickle=False)
    meta = _load_meta(cache)
    zip_points = np.asarray(cache["zip_points"], dtype=np.float64)
    rods = np.asarray(cache["rods"], dtype=np.float64) if "rods" in cache.files else None
    times = np.asarray(cache["times"], dtype=np.float64)
    phases = np.asarray(cache["phases"]) if "phases" in cache.files else np.asarray([""] * len(times))
    stride = max(1, int(args.stride))
    keep = np.arange(0, zip_points.shape[0], stride, dtype=np.int64)
    zip_points = zip_points[keep]
    if rods is not None:
        rods = rods[keep]
    times = times[keep]
    phases = phases[keep]

    fps = float(args.fps if args.fps is not None else meta.get("fps", 30.0)) / stride
    eye, target = _camera_from_meta(meta, args.view)
    right, up, forward = _basis(eye, target)
    projected = np.asarray([_project(frame, target, right, up) for frame in zip_points], dtype=np.float64)
    projected_parts = [projected.reshape(-1, 2)]
    rod_projected = None
    if rods is not None:
        rod_projected = np.asarray([[_project(rod, target, right, up) for rod in frame] for frame in rods], dtype=np.float64)
        projected_parts.append(rod_projected.reshape(-1, 2))
    offset, scale = _fit_transform(np.concatenate(projected_parts, axis=0), int(args.width), int(args.height))
    zip_pixels = _to_pixels(projected, offset, scale)
    zip_depths = np.asarray([_depth(frame, eye, forward) for frame in zip_points], dtype=np.float64)

    rod_pixels = None
    rod_depths = None
    rod_count = 0
    if rods is not None and rod_projected is not None:
        rod_pixels = _to_pixels(rod_projected, offset, scale)
        rod_depths = np.asarray([[_depth(rod, eye, forward) for rod in frame] for frame in rods], dtype=np.float64)
        rod_count = int(rods.shape[1])

    cfg = meta.get("config", {}) if isinstance(meta.get("config", {}), dict) else {}
    rod_radius = float(cfg.get("rods", {}).get("radius", 0.006))
    rod_outer_px = max(7, min(18, int(round(2.0 * rod_radius * scale))))
    rod_inner_px = max(2, min(5, rod_outer_px // 4))
    colors = _rod_colors(meta, rod_count)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    def frames():
        for idx in range(zip_pixels.shape[0]):
            yield _draw_frame(
                zip_pixels,
                zip_depths,
                rod_pixels,
                rod_depths,
                colors,
                rod_outer_px,
                rod_inner_px,
                float(times[idx]),
                _as_text(phases[idx]),
                idx,
                int(zip_pixels.shape[0]),
                int(args.width),
                int(args.height),
                int(args.trail),
                bool(args.no_text),
            )

    _write_frames_h264(args.out, fps, int(args.width), int(args.height), frames())
    print(f"wrote {args.out.resolve()} ({zip_pixels.shape[0]} frames @ {fps:g} fps, view={args.view})")


if __name__ == "__main__":
    main()
