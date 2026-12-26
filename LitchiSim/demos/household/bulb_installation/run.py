"""Install and test a bulb with twin Sharpa hands on CUDA."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .env import Env
from .model import FPS


def record(env, save):
    frames = []
    history = []
    torch.cuda.synchronize(env.device)
    start = time.monotonic()
    for _ in range(env.horizon):
        obs, reward, _, _, info = env.step()
        if save:
            frames.append(
                {
                    k: obs[k][0].clone()
                    for k in (
                        "q",
                        "v",
                        "load",
                        "target",
                        "effort",
                        "correction",
                        "relief",
                    )
                }
            )
        history.append({k: v.clone() for k, v in dict(info, reward=reward).items()})
    torch.cuda.synchronize(env.device)
    elapsed = time.monotonic() - start
    env.station.rigid.validate()
    m = {k: torch.stack([e[k] for e in history]).cpu().numpy() for k in history[0]}
    states = {}
    if save:
        states = {
            k: torch.stack([e[k] for e in frames]).cpu().numpy() for k in frames[0]
        }
        states["lit"] = m["lit"][:, 0]
    if not all(np.isfinite(x).all() for x in (m | states).values()):
        raise FloatingPointError("Nonfinite recording")
    report = {
        "parameters": env.params,
        "frames": env.horizon,
        "worlds": env.n,
        "fps": FPS,
        "device": torch.cuda.get_device_name(env.device),
        "elapsed_with_capture_s": elapsed,
        "completion": m["success"][-1].tolist(),
        "peak": obs["peak"].cpu().tolist(),
        "peak_fields": [
            "arm_speed_ratio",
            "arm_effort_ratio",
            "arm_range_excess_rad",
            "finger_speed_ratio",
            "finger_effort_ratio",
            "finger_range_excess_rad",
            "thread_error_m",
            "spin_speed_rad_s",
            "pad_overlap_m",
            "point_normal_N",
            "fixture_overlap_m",
            "unexpected_overlap_m",
            "unexpected_normal_N",
        ],
        "event_fields": [
            "turned_under_opposition",
            "carried_seated",
            "first_light",
            "unplugged",
        ],
        "peak_clip_up_N_at_samples": m["detent_z"].max(0).tolist(),
        "peak_clip_down_N_at_samples": (-m["detent_z"]).max(0).tolist(),
        "held_frames": m["held"].sum(0).tolist(),
        "lit_frames": m["lit"].sum(0).tolist(),
        "peak_handle_normal_N": m["loads"][:, :, :10]
        .reshape(env.horizon, env.n, 2, 5)
        .sum(-1)
        .max(0)
        .tolist(),
        "peak_lift_m": m["lift"].max(0).tolist(),
        "final": {k: v[-1].tolist() for k, v in m.items()},
    }
    return states, m, report


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    path = parser.add_mutually_exclusive_group()
    path.add_argument("--record", type=Path)
    path.add_argument("--out", type=Path, help="Record and render the first world")
    parser.add_argument(
        "--headless", action="store_true", help="Default unless --out is set"
    )
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--drag", type=float, help="Dry thread friction in N m")
    parser.add_argument(
        "--gentle",
        action="store_true",
        help="End after a low-force probe of the first insertion",
    )
    parser.add_argument(
        "--detent",
        type=float,
        help="Spring stiffness per clip in N/m, zero removes the detents",
    )
    parser.add_argument("--hz", type=int, help="Rigid-body frequency")
    parser.add_argument(
        "--ungrasp", action="store_true", help="Keep the bulb hand open"
    )
    parser.add_argument(
        "--release", action="store_true", help="Open the carrying hand in midair"
    )
    parser.add_argument(
        "--no-power", action="store_true", help="Disconnect the test supply"
    )
    parser.add_argument(
        "--view",
        choices=["ego", "detail", "wide", "socket", "thread", "section"],
        default="detail",
    )
    parser.add_argument("--width", type=int, default=1152)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--ovrtx-python")
    opt = parser.parse_args(argv)
    wp.config.log_level = wp.LOG_WARNING
    folder = opt.record or opt.out
    if folder:
        folder.mkdir(parents=True, exist_ok=False)
    params = {
        k: getattr(opt, k)
        for k in ("hz", "drag", "detent")
        if getattr(opt, k) is not None
    }
    env = Env(
        opt.num_envs,
        opt.device,
        ungrasp=opt.ungrasp,
        release=opt.release,
        powered=not opt.no_power,
        gentle=opt.gentle,
        **params,
    )
    states, m, report = record(env, bool(folder))
    report.update(
        gentle=opt.gentle,
        ungrasp=opt.ungrasp,
        release=opt.release,
        powered=not opt.no_power,
    )
    result = json.dumps(report, indent=2, allow_nan=False)
    print(result)
    if folder:
        (folder / "episode.json").write_text(result + "\n")
        np.savez_compressed(folder / "states.npz", **states)
        np.savez_compressed(folder / "metrics.npz", **m)
    if opt.out:
        from .visual import shoot

        shoot(
            folder,
            folder,
            view=opt.view,
            width=opt.width,
            height=opt.height,
            spp=opt.samples,
            python=opt.ovrtx_python,
            device=opt.device,
        )


if __name__ == "__main__":
    main()
