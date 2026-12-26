"""Tie a round cord around stacked cardboard and lift it with both hands."""

import argparse
import json
import os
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
        "task": "carton-knot",
        "worlds": env.num_envs,
        "frames": env.horizon,
        "success": info["success"].sum().item(),
        "legal": info["legal"].sum().item(),
        "peak": obs["peak"].amax(0).tolist(),
        "wrapped": info["wrapped"].sum().item(),
        "bimanual": info["bimanual"].sum().item(),
        "airborne": info["airborne"].sum().item(),
        "min_final_clearance_m": info["clearance"].amin().item(),
        "peak_separation_error_m": obs["sensors"][:, 10].amax().item(),
        "max_extension_fraction": obs["sensors"][:, 11].amax().item(),
        "failed_worlds": torch.nonzero(~info["success"]).flatten().tolist(),
        "batch_ms": elapsed * 1000 / ((env.horizon - 1) * env.ticks),
        "stopped": (obs["stop"] != 0).sum().item(),
        "box_final": obs["box"][0].tolist(),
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
    ap.add_argument(
        "--spread",
        action="store_true",
        help="Vary friction coefficients and stack mass by up to 3 percent",
    )
    ap.add_argument(
        "--skip",
        action="store_true",
        help="Run the same lift without crossing the ends",
    )
    ap.add_argument(
        "--drop", action="store_true", help="Release both cord ends while suspended"
    )
    for k in cfg:
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=cfg[k])
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--width", type=int, default=1152)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument(
        "--view", choices=["ego", "service", "wide", "top", "knot"], default="service"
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
        spread=args.spread,
        skip=args.skip,
        drop=args.drop,
        **{k: getattr(args, k) for k in cfg},
    )
    states, report = record(env, bool(path))
    report["reference"] = {
        k: getattr(args, k) for k in (*cfg, "spread", "skip", "drop")
    }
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
