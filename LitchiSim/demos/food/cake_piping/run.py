"""Run and optionally render a dual-hand cake piping episode on CUDA."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .env import Env
from .model import FPS, N

PEAK_FIELDS = (
    "arm_speed_ratio",
    "arm_torque_ratio",
    "arm_limit_excess_rad",
    "finger_speed_ratio",
    "finger_torque_ratio",
    "finger_limit_excess_rad",
    "grip_overlap_m",
    "grip_contact_N",
    "rim_overlap_m",
    "rim_contact_N",
    "cradle_overlap_m",
    "unexpected_overlap_m",
    "unexpected_contact_N",
    "rows",
)


def record(env, save):
    history = []
    frames = []
    torch.cuda.synchronize(env.device)
    start = time.monotonic()
    for _ in range(env.horizon):
        o, reward, _, _, info = env.step()
        if save:
            frames.append(
                {
                    k: o[k][0].clone()
                    for k in (
                        "q",
                        "v",
                        "load",
                        "target",
                        "effort",
                        "surface",
                        "cream",
                    )
                }
            )
        history.append({k: v.clone() for k, v in dict(info, reward=reward).items()})
    torch.cuda.synchronize(env.device)
    elapsed = time.monotonic() - start
    env.station.rigid.validate()

    def collect(buffer):
        return {
            k: torch.stack([entry[k] for entry in buffer]).cpu().numpy()
            for k in buffer[0]
        }

    m = collect(history)
    states = collect(frames) if frames else {}
    if not all(np.isfinite(a).all() for a in (m | states).values()):
        raise FloatingPointError("Nonfinite trajectory")
    report = {
        "parameters": env.params,
        "seed": env.seed,
        "worlds": env.n,
        "actions": N,
        "frames": env.horizon,
        "fps": FPS,
        "device": torch.cuda.get_device_name(env.device),
        "elapsed_with_capture_s": elapsed,
        "peak_fields": PEAK_FIELDS,
        "peak": o["peak"].cpu().tolist(),
        "completion": m["success"][-1].tolist(),
        "opposing_grasp_frames": m["held"].sum(0).tolist(),
        "peak_lifts_m": m["lift"].max(0).tolist(),
        "support_frames": m["supported"].sum(0).tolist(),
        "final": {
            k: v[-1].tolist() for k, v in m.items() if k not in ("load", "reward")
        },
    }
    if save:
        states["initial"] = env.station.rigid.initial_q.numpy()
    return states, m, report


def main(argv=None, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--record", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--headless", action="store_true", help="Default unless --out is set"
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument(
        "--seed",
        type=int,
        help="Vary the initial bearing angle and bag position outside the nominal first world",
    )
    p.add_argument(
        "--pressure",
        type=float,
        help="Finger squeeze stroke scale, zero holds without squeezing",
    )
    p.add_argument("--drag", type=float, help="Bearing damping in N m s per radian")
    p.add_argument("--viscosity", type=float, help="Plastic viscosity in Pa s")
    p.add_argument("--gap", type=float, help="Approach clearance reference in metres")
    p.add_argument("--hz", type=int, help="Rigid solver frequency")
    controls = p.add_mutually_exclusive_group()
    controls.add_argument(
        "--release", action="store_true", help="Open the bag hand in mid-air"
    )
    controls.add_argument(
        "--ungrasp", action="store_true", help="Keep the bag hand open"
    )

    controls.add_argument(
        "--no-turn",
        action="store_true",
        help="Keep the rim hand above the plate",
    )
    p.add_argument("--width", type=int, default=1152)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument(
        "--view",
        choices=("ego", "detail", "wide", "top", "nozzle", "grip", "finish"),
        default="detail",
    )
    p.add_argument("--ovrtx-python")
    opt = p.parse_args(argv)
    wp.config.log_level = wp.LOG_WARNING
    folder = opt.record or opt.out
    if folder:
        folder.mkdir(parents=True, exist_ok=False)
    options = {
        k: getattr(opt, k)
        for k in (
            "hz",
            "viscosity",
            "gap",
            "pressure",
            "drag",
            "seed",
            "ungrasp",
            "release",
            "no_turn",
        )
        if getattr(opt, k) is not None
    }
    env = Env(opt.num_envs, opt.device, **options)
    states, m, report = record(env, bool(folder))
    report.update(options)
    if not folder:
        report = {
            "worlds": env.n,
            "successes": sum(report["completion"]),
            "seconds": report["elapsed_with_capture_s"],
        }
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
            opt.out,
            view=opt.view,
            width=opt.width,
            height=opt.height,
            spp=opt.samples,
            python=opt.ovrtx_python,
            device=opt.device,
        )


if __name__ == "__main__":
    main()
