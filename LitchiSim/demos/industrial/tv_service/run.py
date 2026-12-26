"""Inspect a board or service the two rear TV brackets with Wuji hands."""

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
        "task": "tv" if env.tv else "board",
        "worlds": env.num_envs,
        "frames": env.horizon,
        "success": info["success"].sum().item(),
        "legal": info["legal"].sum().item(),
        "peak": obs["peak"].amax(0).tolist(),
        "history": obs["history"][0].tolist(),
        "finish": obs["q"][0, 68:].tolist(),
        "sim_steps_per_sec": env.num_envs * (env.horizon - 1) * env.ticks / elapsed,
    }
    samples = {}
    if save:
        samples = {
            k: torch.stack([x[k] for x in frames]).cpu().numpy() for k in frames[0]
        }
        if not all(np.isfinite(x).all() for x in samples.values()):
            raise FloatingPointError("Non-finite trajectory")
        samples["tv"] = np.array(env.tv)
    return samples, report


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__)
    output = ap.add_mutually_exclusive_group()
    output.add_argument("--record", type=Path)
    output.add_argument("--out", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=1)
    cfg = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
    ap.add_argument("--task", choices=["board", "tv"], default=cfg["task"])
    for k in ("motor", "stroke", "offset", "probe_bias"):
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=cfg[k])
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--width", type=int, default=1152)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--view", choices=["service", "wide"], default="service")
    ap.add_argument("--ovrtx-python", type=Path, default=os.environ.get("OVRTX_PYTHON"))
    args = ap.parse_args(argv)
    path = args.record or args.out
    if path:
        path.mkdir(parents=True, exist_ok=False)
    wp.config.log_level = wp.LOG_WARNING
    env = Env(args.num_envs, args.device, **{k: getattr(args, k) for k in cfg})
    states, report = record(env, bool(path))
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
