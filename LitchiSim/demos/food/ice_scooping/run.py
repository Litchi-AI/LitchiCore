"""Run and optionally render a complete CUDA ice transfer."""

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
    "ice_overlap_m",
    "ice_contact_N",
    "fixture_overlap_m",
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
                        "thermal",
                        "water",
                        "film_um",
                        "mu",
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
        "peak_carried": m["carried"][-1].sum(1).tolist(),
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
        help="Perturb ice and handles outside the nominal first world",
    )
    p.add_argument("--friction", type=float, help="Ice sliding friction coefficient")
    p.add_argument("--hz", type=int, help="Rigid solver frequency")
    p.add_argument("--ice-c", type=float, help="Initial ice temperature in Celsius")
    p.add_argument("--room-c", type=float, help="Room and contact bath in Celsius")
    p.add_argument(
        "--handle-um", type=float, help="Initial film on scoop grip in micrometres"
    )
    p.add_argument("--rest-s", type=int, help="Simulated idle seconds before reaching")
    p.add_argument(
        "--no-lubrication",
        dest="lubricate",
        default=None,
        action="store_false",
        help="Keep dry friction while heat and water still evolve",
    )
    controls = p.add_mutually_exclusive_group()
    controls.add_argument(
        "--release", action="store_true", help="Open the scoop hand in midair"
    )
    controls.add_argument(
        "--ungrasp", action="store_true", help="Keep the fingers open"
    )
    controls.add_argument(
        "--level", action="store_true", help="Keep the scoop nose up over the cup"
    )
    p.add_argument("--width", type=int, default=1152)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument(
        "--view",
        choices=("ego", "detail", "wide", "top", "rim", "macro", "grip"),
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
            "friction",
            "ice_c",
            "room_c",
            "handle_um",
            "rest_s",
            "lubricate",
            "seed",
            "ungrasp",
            "release",
            "level",
        )
        if getattr(opt, k) is not None
    }
    env = Env(opt.num_envs, opt.device, **options)
    states, m, report = record(env, bool(folder))
    report.update(options)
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
