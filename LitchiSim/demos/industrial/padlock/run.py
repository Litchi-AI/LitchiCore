"""Open a handheld padlock with a free key inserted through the bottom plate."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml

from .env import Env


def record(env, save):
    frames = []
    s = env.station
    start = None
    for i in range(env.horizon):
        obs, _, _, _, info = env.step()
        if i == 0:
            torch.cuda.synchronize(env.device)
            start = time.perf_counter()
        if save:
            frames.append({k: v[0].clone() for k, v in (obs | info).items()})
    torch.cuda.synchronize(env.device)
    elapsed = time.perf_counter() - start
    s.sim.validate()
    report = {
        "task": "padlock",
        "worlds": env.num_envs,
        "frames": env.horizon,
        "success": info["success"].sum().item(),
        "legal": info["legal"].sum().item(),
        "peak": obs["peak"].amax(0).tolist(),
        "stages": (obs["events"][:, :8] > 0.0).sum(0).tolist(),
        "events": obs["events"][0].tolist(),
        ("peak_pull_N" if s.bench else "peak_keyway_N"): obs["events"][:, 13]
        .amax()
        .item(),
        "batch_ms": elapsed * 1000 / ((env.horizon - 1) * env.ticks),
        "stopped": (obs["stop"] != 0).sum().item(),
        "finish": obs["q"][0, 54:].tolist(),
        "sim_steps_per_sec": env.num_envs * (env.horizon - 1) * env.ticks / elapsed,
    }
    samples = {}
    if save:
        samples = {
            k: torch.stack([x[k] for x in frames]).cpu().numpy() for k in frames[0]
        }
        if not all(np.isfinite(x).all() for x in samples.values()):
            raise FloatingPointError("Non-finite trajectory")
    return samples, report


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__)
    output = ap.add_mutually_exclusive_group()
    output.add_argument("--record", type=Path)
    output.add_argument("--out", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=1)
    cfg = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
    ap.add_argument("--wrong-key", action="store_true")
    ap.add_argument(
        "--bench",
        action="store_true",
        help="Run the original transfer fixture with a captive key",
    )
    bench = "--bench" in (sys.argv[1:] if argv is None else argv)
    if bench:
        cfg = {k: v for k, v in cfg.items() if k not in ("pinch", "tilt")}
    else:
        cfg = {k: cfg[k] for k in ("seat", "turn", "hold", "pinch", "tilt")}
    for k in cfg:
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=cfg[k])
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--width", type=int, default=1152)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument(
        "--view",
        choices=["service", "wide", "mechanism", "key"]
        + ([] if bench else ["ego", "grip", "follow"]),
        default="service",
    )
    ap.add_argument("--ovrtx-python", type=Path, default=os.environ.get("OVRTX_PYTHON"))
    args = ap.parse_args(argv)
    path = args.record or args.out
    if path:
        path.mkdir(parents=True, exist_ok=False)
    wp.config.log_level = wp.LOG_WARNING
    env = Env(
        args.num_envs,
        args.device,
        wrong_key=args.wrong_key,
        bench=args.bench,
        **{k: getattr(args, k) for k in cfg},
    )
    states, report = record(env, bool(path))
    report["reference"] = {k: getattr(args, k) for k in (*cfg, "wrong_key", "bench")}
    result = json.dumps(report, indent=2, allow_nan=False)
    print(result, flush=True)
    if path:
        (path / "episode.json").write_text(result + "\n")
        np.savez_compressed(path / "states.npz", **states)
    if args.out:
        from .visual import shoot

        shoot(
            states,
            path,
            args.view,
            args.width,
            args.height,
            args.samples,
            args.ovrtx_python,
            args.device,
        )


if __name__ == "__main__":
    main()
