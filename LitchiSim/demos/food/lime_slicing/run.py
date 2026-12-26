"""Run a two-arm slicing episode on CUDA and optionally render it through OVRTX."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .arms import FPS
from .env import Env


def record(env, save):
    station = env.station
    g = station.g.geo
    frames, history = [], []
    torch.cuda.synchronize(env.device)
    start = time.monotonic()
    for _ in range(env.horizon):
        obs, reward, _, _, info = env.step()
        if save:
            frames.append(
                {
                    k: v[0].clone() if k != "owner" else v[0].to(torch.int8)
                    for k, v in obs.items()
                }
            )
        history.append({k: v.clone() for k, v in dict(info, reward=reward).items()})
    torch.cuda.synchronize(env.device)
    elapsed = time.monotonic() - start
    station.arm.validate()
    metrics = {
        k: torch.stack([entry[k] for entry in history]).cpu().numpy()
        for k in history[0]
    }
    if not all(np.isfinite(a).all() for a in metrics.values()):
        raise FloatingPointError("Non-finite metrics")
    peak = station.peak.numpy()
    report = {
        "worlds": env.num_envs,
        "hz": FPS,
        "frames": env.horizon,
        "ticks_per_action": env.ticks,
        "arm_hz": round(1.0 / station.dt),
        "fruit_hz": round(station.substeps / station.dt),
        "configuration": env.params,
        "device": torch.cuda.get_device_name(env.device),
        "material_cells": g.nodes,
        "dims": [int(i) for i in g.dims],
        "elapsed_including_graph_s": elapsed,
        "pieces": metrics["pieces"][-1].tolist(),
        "mass_kg": station.g.b.mass.numpy()
        .reshape(env.num_envs, 2, -1)
        .sum(-1)
        .tolist(),
        "fracture_work_J": metrics["work"][-1, :, :, 0].tolist(),
        "sweep_flags": env.flags[:, :, 1].cpu().tolist(),
        "completion": metrics["success"][-1].tolist(),
        "protection_stop": metrics["stopped"][-1].tolist(),
        "peak_force_N": station.max_load.numpy().tolist(),
        "peak_speed_fraction": peak[:, 0].tolist(),
        "peak_torque_fraction": peak[:, 1].tolist(),
        "peak_joint_violation": peak[:, 2].tolist(),
        "peak_overlap_m": station.diag.numpy()[:, :4].tolist(),
        "peak_dynamics": station.diag.numpy()[:, 4:7].tolist(),
        "blunt_depth_m": station.diag.numpy()[:, 8].tolist(),
        "blade_board_overlap_m": station.diag.numpy()[:, 9].tolist(),
        "load_peak_at_samples_N": metrics["load"].max(0).tolist(),
        "note": "Completion is measured on CUDA. The offline verifier also checks recorded topology, work and contacts in lane zero.",
    }
    states = None
    if save:
        states = dict(
            body=g.body.reshape(g.dims),
            pitch=g.pitch,
            origin=g.origin,
            dt=station.dt,
            **{k: torch.stack([f[k] for f in frames]).cpu().numpy() for k in frames[0]},
        )
        if station.trace is not None:
            states["trace"] = station.trace.numpy()
        if not all(np.isfinite(a).all() for a in states.values()):
            raise FloatingPointError("Non-finite recording")
    return states, metrics, report


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__)
    output = ap.add_mutually_exclusive_group()
    output.add_argument(
        "--record", type=Path, help="New directory for the trajectory and metrics"
    )
    output.add_argument("--out", type=Path, help="Record and render")
    ap.add_argument(
        "--wrist", action="store_true", help="Compare the rigid wrist-mounted tools"
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument(
        "--disable-cut", action="store_true", help="Disable material removal"
    )
    ap.add_argument(
        "--depth", type=float, help="Minimum commanded blade height in metres"
    )
    ap.add_argument(
        "--toughness", type=float, help="Pulp cutting work in joules per square metre"
    )
    ap.add_argument(
        "--hold", type=float, help="Height of the press above the board in metres"
    )
    ap.add_argument("--yaw", type=float, help="Knife heading in degrees about board Z")
    ap.add_argument(
        "--tilt", type=float, help="Knife inclination in degrees about the edge"
    )
    ap.add_argument(
        "--shift", type=float, help="Translate the draw in board X, in metres"
    )
    ap.add_argument("--pitch", type=float, help="Material grid spacing in metres")
    ap.add_argument("--peel", type=float, help="Lateral withdrawal in metres")
    ap.add_argument("--seconds", type=float, help="Record a shorter control window")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--width", type=int, default=1152)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument(
        "--view", choices=["detail", "board", "wide", "hands"], default="hands"
    )
    ap.add_argument("--ovrtx-python", type=Path, default=os.environ.get("OVRTX_PYTHON"))
    args = ap.parse_args(argv)
    path = args.out or args.record
    if path:
        path.mkdir(parents=True, exist_ok=False)
    wp.config.log_level = wp.LOG_WARNING
    params = {
        k: getattr(args, k)
        for k in (
            "depth",
            "hold",
            "toughness",
            "yaw",
            "tilt",
            "shift",
            "pitch",
            "peel",
            "seconds",
        )
        if getattr(args, k) is not None
    }
    env = Env(
        args.num_envs,
        args.device,
        dex=not args.wrist,
        disable_cut=args.disable_cut,
        trace=bool(path),
        **params,
    )
    states, metrics, report = record(env, bool(path))
    report["cut_enabled"] = not args.disable_cut
    result = json.dumps(report, allow_nan=False, indent=2)
    print(result, flush=True)
    if path:
        (path / "episode.json").write_text(result + "\n")
        np.savez_compressed(path / "states.npz", **states)
        np.savez_compressed(path / "metrics.npz", **metrics)
    if args.out:
        from .visual import shoot

        shoot(
            states,
            args.out,
            view=args.view,
            width=args.width,
            height=args.height,
            spp=args.samples,
            python=args.ovrtx_python,
            device=args.device,
        )


if __name__ == "__main__":
    main()
