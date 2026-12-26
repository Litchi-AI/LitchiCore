"""Rotate a pole-trimmed lime under load and pare off the remaining green skin."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import warp as wp

from demos.food.lime_slicing.run import record

from .env import Env


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(description=__doc__, prog=prog)
    output = ap.add_mutually_exclusive_group()
    output.add_argument(
        "--record", type=Path, help="New directory for state and metrics"
    )
    output.add_argument(
        "--out", type=Path, help="New directory for recording and OVRTX render"
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", default=1, type=int)
    ap.add_argument(
        "--disable-cut", action="store_true", help="Remove sharp edge fracture only"
    )
    params = dict(
        turn="Wrist excursion per regrasp in degrees",
        radius="Nominal blade offset from the lime axis in metres",
        hold="Fingertip reference height above the board in metres",
        depth="Commanded edge height in metres",
        toughness="Pulp cutting work in J per square metre",
        pitch="Material spacing in metres",
        seconds="Shorter observation window in seconds",
    )
    for name, help_text in params.items():
        ap.add_argument("--" + name, type=float, help=help_text)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--width", type=int, default=1152)
    ap.add_argument("--height", type=int, default=864)
    ap.add_argument(
        "--view", choices=["ego", "hands", "detail", "board", "wide"], default="hands"
    )
    ap.add_argument("--ovrtx-python", type=Path, default=os.environ.get("OVRTX_PYTHON"))
    args = ap.parse_args(argv)
    path = args.record or args.out
    if path:
        path.mkdir(parents=True, exist_ok=False)
    wp.config.log_level = wp.LOG_WARNING
    config = {k: getattr(args, k) for k in params if getattr(args, k) is not None}
    env = Env(
        args.num_envs,
        args.device,
        disable_cut=args.disable_cut,
        trace=bool(path),
        **config,
    )
    states, metrics, report = record(env, bool(path))
    report["cut_enabled"] = not args.disable_cut
    for k in (
        "legal",
        "peeled",
        "recovered",
        "retained",
        "rotation",
        "settled",
        "usable",
    ):
        report[k] = metrics[k][-1].tolist()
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
            python=args.ovrtx_python,
            device=args.device,
            view=args.view,
            width=args.width,
            height=args.height,
            spp=args.samples,
        )


if __name__ == "__main__":
    main()
