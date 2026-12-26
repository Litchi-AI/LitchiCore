"""Simulate and score the Newton film, then render its USD replay with OVRTX."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

from . import shot
from .scene import ROOT, load_inputs


def simulate(cfg: dict, output: Path) -> None:
    """Run the scene as the runner does (pre-roll, steps, its checks) and write bag.npz and simulation.json."""
    import warp as wp

    from .scene import build

    wp.init()
    setup = build(cfg)
    bag = setup.runtime_backend
    bag.keep_substeps()
    render, S, triangles = bag.render_mesh(dict(cfg.get("render_mesh", {}) or {}))
    started = time.perf_counter()
    for _ in range(int(setup.warmup_seconds / setup.dt)):
        setup.warmup_step()
    points, base, render_ms = [], [], []

    def keep():
        base.append(bag.film_world().astype(np.float32))
        t0 = time.perf_counter()
        out = render.update(bag.state[0].particle_q, bag.start, bag.clock)
        wp.synchronize_device(bag.device)
        render_ms.append((time.perf_counter() - t0) * 1000.0)
        points.append(out.numpy().copy())

    keep()
    # The film runs at its own rate: the solver substep nearest to each film frame (within 0.9 ms).
    rate, film = bag.spec.substeps * shot.FPS / shot.VIDEO_FPS, [base[0]]
    for k in range(int(setup.duration / setup.dt)):
        setup.step(k * setup.dt, {})
        keep()
        while round(len(film) * rate) <= (k + 1) * bag.spec.substeps:
            film.append(bag.substate(round(len(film) * rate) - 1 - k * bag.spec.substeps).astype(np.float32))
    report = setup.verify()
    traces = load_inputs(cfg)[1]["arms"].get("measurements", {})
    np.savez_compressed(output / "bag.npz", **traces, points=np.array(points), base=np.array(base),
                        film=np.array(film), film_fps=shot.VIDEO_FPS,
                        triangles=triangles.astype(np.int32), frame0=1, h=bag.grid["h"],
                        render_h=(S @ bag.grid["h"]).astype(np.float32), contents_dz=bag.contents_dz,
                        rest_pairs=bag.rest_pairs, rest_lengths=bag.rest_lengths)
    steady = np.asarray(bag.ms_per_frame)
    report = dict(model=bag.info, verification=report, frames=bag.frames, wall_s=round(time.perf_counter() - started, 1),
                  geometry=cfg["inputs"].get("geometry") or "procedural",
                  ms_per_frame=None if not len(steady) else dict(
                      mean=float(steady.mean()), p95=float(np.percentile(steady, 95)), max=float(steady.max())),
                  render_mesh_ms=dict(mean=float(np.mean(render_ms[2:])), p95=float(np.percentile(render_ms[2:], 95)))
                  if len(render_ms) > 2 else None)
    (output / "simulation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"simulated {bag.frames} frames in {report['wall_s']} s with render mesh times {report['render_mesh_ms']} ms",
          flush=True)


def score(cfg: dict, geometry: dict, record: Path, output: Path) -> None:
    from .metrics import failures, score_record, summary

    with np.load(record) as data:
        result = score_record(geometry, data, device=(cfg.get("sim") or {}).get("device"))
    failed = failures(result["per_frame"], cfg["verification"], "max_inside_points")
    (output / "metrics.json").write_text(json.dumps(dict(summary=summary(result), failures=failed, result=result)) + "\n")
    print(json.dumps(summary(result)), flush=True)
    if failed:
        raise SystemExit("trash-bag checks failed: " + "; ".join(failed))


def side_by_side(reference: Path, video: Path, output: Path, ffmpeg: Path | None) -> None:
    from litchisim.render.video import _ffmpeg_executable

    subprocess.run([_ffmpeg_executable(ffmpeg), "-loglevel", "error", "-y", "-i", str(reference), "-i", str(video),
                    "-filter_complex", "[0:v]scale=960:540,setsar=1[a];[1:v]scale=960:540,setsar=1[b];[a][b]hstack",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(output)], check=True)


def grade(frames: Path, video: Path, fps: float, filters: str, ffmpeg: Path | None) -> None:
    """Encode the rendered frames with the lens falloff and film grain of ``render.grade``, then drop the frames."""
    from litchisim.render.video import _ffmpeg_executable

    subprocess.run([_ffmpeg_executable(ffmpeg), "-loglevel", "error", "-y", "-framerate", str(fps),
                    "-i", str(frames / "%06d.png"), "-vf", filters, "-c:v", "libx264", "-preset", "slow",
                    "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)], check=True)
    shutil.rmtree(frames)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "trash_bag.yaml")
    parser.add_argument("--dynamic", action="store_true", help="solve the robot and free drawstring knots offline")
    parser.add_argument("--frames", type=int, help=f"simulate and render shot frames 1..N (default {shot.FRAMES})")
    parser.add_argument("--record", type=Path, help="reuse an earlier run's bag.npz instead of simulating")
    parser.add_argument("--no-render", action="store_true", help="simulate and score only")
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter, defaults to this Python")
    parser.add_argument("--device", default="cuda:0", help="OVRTX CUDA device")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, default=32,
                        help="path-tracing samples per pixel; more than one pass of 32 may never converge here")
    parser.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=True,
                        help="use native OptiX unless --oidn-library is provided")
    parser.add_argument("--oidn-library", type=Path)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--reference", type=Path, help="a reference video for side_by_side.mp4")
    args = parser.parse_args(argv)
    if args.width <= 0 or args.width % 2 or args.samples <= 0:
        parser.error("width must be positive and even; samples must be positive")
    output = args.out.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg["sim"]["device"] = args.device
    if args.dynamic:
        cfg.setdefault("robot", {})["dynamic"] = True
    if args.frames is not None:
        cfg.setdefault("sim", {})["duration"] = args.frames / shot.FPS
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    record = args.record.expanduser().resolve() if args.record else output / "bag.npz"
    if args.record is None:
        simulate(cfg, output)
    geometry, plan = load_inputs(cfg)
    score(cfg, geometry, record, output)
    if args.no_render:
        return 0

    from .export_replay import write_replay
    from litchisim.render.ovrtx.stage import environment_options, render_usd

    render = cfg["render"]
    with np.load(record) as data:
        traces = plan["arms"].get("measurements", {})
        if ("robot_q" in data) != bool(traces):
            raise ValueError("the replay record must use the same robot.dynamic setting")
        missing = [key for key in ("film", "film_fps", *traces) if key not in data]
        if missing:
            raise ValueError(f"{record} has no {', '.join(missing)}: it predates the film's own frame rate. "
                             "Run again without --record to simulate and record a new one")
        if not all(np.allclose(data[key], value, atol=1.e-6) for key, value in traces.items()):
            raise ValueError("robot, knots or cord loads do not match the recorded film")
        fps, count = write_replay(geometry, plan, data, output / "replay.usdc", cfg, args.device)
    video = render_usd(output / "replay.usdc", output / "render", start=0, end=count - 1, fps=fps,
                       resolution=(args.width, 2 * round(args.width * 9 / 32)), samples=args.samples,
                       max_bounces=render["max_bounces"],
                       denoise=args.denoise and args.oidn_library is None, oidn_library=args.oidn_library,
                       camera_name="ReleaseCamera", device=args.device, python=args.python, ffmpeg=args.ffmpeg,
                       write_png=True, **environment_options(cfg))
    grade(output / "render" / "rgb", video, fps, render["grade"], args.ffmpeg)
    manifest_path = output / "render" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["physics"] = ("Recorded Newton VBD trash-bag film, read at the film's frame rate; the renderer advances no "
                           "physics. Pleats below the solver's cell size are drawn from the recorded compression.")
    manifest["lighting"] = render["ovrtx"]["environment"]
    manifest["motion"] = plan["arms"]["report"]["model"]
    manifest["metrics"] = "../metrics.json"
    if args.record is None:
        manifest["simulation"] = "../simulation.json"
    with record.open("rb") as stream:
        manifest["record_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if args.reference:
        side_by_side(args.reference.expanduser().resolve(), video, output / "side_by_side.mp4", args.ffmpeg)
    print(video)
    return 0


if __name__ == "__main__":
    sys.exit(main())
