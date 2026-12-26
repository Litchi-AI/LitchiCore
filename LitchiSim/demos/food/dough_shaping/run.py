"""Run a two-arm dough shaping episode on CUDA and optionally render it through OVRTX."""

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
    g = station.g
    frames, history = [], []
    torch.cuda.synchronize(env.device)
    start = time.monotonic()
    for _ in range(env.horizon):
        obs, reward, _, _, info = env.step()
        if save:
            frames.append(
                {k: v[0].clone() for k, v in obs.items() if k not in ("xd", "rest")}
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
    peak = g.s.peak.numpy()
    controls = station.peak.numpy()
    rolled = metrics["broken"] == 0
    report = {
        "hands": env.hands,
        "roll_only": env.roll_only,
        "worlds": env.num_envs,
        "hz": FPS,
        "frames": env.horizon,
        "ticks_per_action": env.ticks,
        "configuration": env.params,
        "device": torch.cuda.get_device_name(env.device),
        "nodes": len(g.pos),
        "bonds": len(g.bonds),
        "cells": len(g.cells),
        "elapsed_including_graph_s": elapsed,
        "completion": metrics["success"][-1].tolist(),
        "peak_speed_fraction": controls[:, 0].tolist(),
        "peak_torque_fraction": controls[:, 1].tolist(),
        "peak_wrist_load_N": peak[:, 4:6].tolist(),
        "min_cell_volume_ratio": (1.0 - peak[:, 0]).tolist(),
        "max_node_speed_m_s": peak[:, 2].tolist(),
        "peak_contact_N_at_samples": metrics["contact"].max(0).tolist(),
        "load_channels": ["roller", "cutting resistance", "front jaw", "rear jaw"],
        "max_uncut_extent_mm": (
            1000.0 * np.where(rolled, metrics["extent"], 0.0).max(0)
        ).tolist(),
        "min_uncut_mean_height_mm": (
            1000.0 * np.where(rolled, metrics["height"], 1.0).min(0)
        ).tolist(),
        "final": {key: val[-1].tolist() for key, val in metrics.items()},
    }
    if env.hands:
        report["peak_tool_load_N"] = report.pop("peak_wrist_load_N")
        report["load_channels"] = [
            "roller",
            "cutting resistance",
            "right thumb",
            "right index",
        ]
        report["peak_handle_load_N_per_digit"] = metrics["grip_N"].max(axis=0).tolist()
        report["opposing_grasp_frames"] = metrics["held"].sum(axis=0).tolist()
        report["actions"] = env.action_space.shape[1]
    states = None
    if save:
        states = dict(
            hands=np.array(env.hands),
            roll_only=np.array(env.roll_only),
            yaw=np.array(env.params["yaw"]),
            initial=g.pos,
            bonds=g.bonds,
            cells=g.cells,
            dt=station.dt,
            **{k: torch.stack([f[k] for f in frames]).cpu().numpy() for k in frames[0]},
        )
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
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument(
        "--hands",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Actuated Sharpa Wave hands and free tools",
    )
    ap.add_argument(
        "--ungrasp", action="store_true", help="Keep the hands open during tool strokes"
    )
    ap.add_argument("--disable-cut", action="store_true", help="Keep every bond intact")
    ap.add_argument(
        "--headless", action="store_true", help="Default unless --out is set"
    )
    for key, text in {
        "shear": "Lattice spring stiffness in N/m",
        "flow": "Plastic rest length relaxation rate in 1/s",
        "yield-strain": "Dimensionless elastic strain before flow",
        "depth": "Nominal blade clearance above the board (m)",
        "toughness": "Fracture energy per area (J/m^2)",
        "gap": "Nominal roller gap (m)",
        "offset": "Cut and pinch translation in y (m)",
        "close": "Target half-spacing of opposed fingers (m)",
        "yaw": "Blade yaw (radians)",
        "friction": "Coefficient of board friction",
    }.items():
        ap.add_argument("--" + key, type=float, help=text)
    ap.add_argument("--substeps", type=int)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--width", type=int, default=1152)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument(
        "--view", choices=["ego", "detail", "board", "wide"], default="detail"
    )
    ap.add_argument("--ovrtx-python", type=Path, default=os.environ.get("OVRTX_PYTHON"))
    ap.add_argument(
        "--roll-only",
        action="store_true",
        help="Hold one rolling pin with both hands and flatten an intact sheet",
    )
    args = ap.parse_args(argv)
    if args.view == "ego" and not args.roll_only:
        ap.error("--view ego requires --roll-only")
    if args.roll_only and not args.hands:
        ap.error("--roll-only requires hands")
    path = args.out or args.record
    if path:
        path.mkdir(parents=True, exist_ok=False)
    wp.config.log_level = wp.LOG_WARNING
    params = {
        k: getattr(args, k)
        for k in (
            "shear",
            "flow",
            "yield_strain",
            "depth",
            "gap",
            "toughness",
            "yaw",
            "offset",
            "close",
            "friction",
            "substeps",
        )
        if getattr(args, k) is not None
    }
    env = Env(
        args.num_envs,
        args.device,
        disable_cut=args.disable_cut,
        hands=args.hands,
        roll_only=args.roll_only,
        ungrasp=args.ungrasp,
        **params,
    )
    states, metrics, report = record(env, bool(path))
    report["cut_enabled"] = not args.disable_cut
    report["ungrasp"] = args.ungrasp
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
