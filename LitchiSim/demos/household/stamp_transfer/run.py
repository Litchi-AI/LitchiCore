"""Pick, ink, print and return a loose woodblock on a CUDA printing bench."""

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
from .motion import FPS


def record(env, path):
    frames = []
    metrics = []
    torch.cuda.synchronize(env.device)
    start = time.monotonic()
    for _ in range(env.horizon):
        obs, reward, _, _, info = env.step()
        if path:
            frames.append({k: v[0].clone() for k, v in obs.items()})
            metrics.append({k: v.clone() for k, v in dict(info, reward=reward).items()})
    torch.cuda.synchronize(env.device)
    elapsed = time.monotonic() - start
    env.station.arm.validate()
    error = (obs["dose"] + obs["ink"] - obs["acquired"]).abs().amax().item()
    total = obs["image"].sum((1, 2))
    report = dict(
        worlds=env.num_envs,
        frames=env.horizon,
        fps=FPS,
        steps_per_action=env.ticks,
        elapsed_s=elapsed,
        device=torch.cuda.get_device_name(env.device),
        params=env.params,
        ink_balance_error=error,
        max_dose_error=(total - obs["dose"].sum(1)).abs().amax().item(),
        pigment=total.tolist(),
        peak=obs["peak"].tolist(),
        **{k: v.tolist() for k, v in info.items()},
    )
    states = None
    if path:
        states = {
            k: torch.stack([f[k] for f in frames]).cpu().numpy() for k in frames[0]
        }
        history = {
            k: torch.stack([f[k] for f in metrics]).cpu().numpy() for k in metrics[0]
        }
        if any(not np.isfinite(v).all() for v in (*states.values(), *history.values())):
            raise FloatingPointError("Invalid recording")
        np.savez_compressed(path / "states.npz", **states)
        np.savez_compressed(path / "metrics.npz", **history)
        (path / "episode.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
    return report, states


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__)
    dest = ap.add_mutually_exclusive_group()
    dest.add_argument("--record", type=Path)
    dest.add_argument("--out", type=Path)
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ink", type=float, help="Pad saturation between zero and one")
    ap.add_argument("--depth", type=float, help="Overtravel of each press in metres")
    ap.add_argument("--shift", type=float, help="Horizontal print offset in metres")
    ap.add_argument("--seconds", type=float)
    ap.add_argument(
        "--skip", action="store_true", help="Pass above the pad without touching it"
    )
    ap.add_argument("--spread", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--drop", action="store_true", help="Open the fingers after pickup")
    ap.add_argument(
        "--view", choices=["ego", "overview", "close", "hands"], default="hands"
    )
    ap.add_argument("--ovrtx-python", type=Path, default=os.environ.get("OVRTX_PYTHON"))
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--samples", type=int, default=16)
    args = ap.parse_args(argv)
    wp.config.log_level = wp.LOG_WARNING
    config = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
    config.update({k: getattr(args, k) for k in config if getattr(args, k) is not None})
    path = args.out or args.record
    if path:
        path.mkdir(parents=True, exist_ok=False)
    env = Env(args.num_envs, args.device, **config)
    report, states = record(env, path)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.out:
        from .visual import shoot

        print(
            shoot(
                states,
                path,
                python=args.ovrtx_python,
                view=args.view,
                width=args.width,
                height=args.height,
                spp=args.samples,
                device=args.device,
            )
        )
    return 0


if __name__ == "__main__":
    main()
