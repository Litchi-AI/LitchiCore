"""Drive a temporary nail and optionally turn the same hammer to pull it."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.core.demo_registry import get_demo

from .motion import TURN
from .simulate import evaluate, rig, simulate


def run_task(p, args, cfg, resume=None):
    if args.record and args.record.exists():
        p.error("Choose a fresh destination")
    if args.renderer_python and not args.record:
        p.error("Supply --record for rendering")
    d = simulate(**cfg, resume=resume)
    result = evaluate(d)
    report = json.dumps({"config": cfg, **result}, indent=2, allow_nan=False)
    print(report, flush=True)
    if args.record:
        args.record.mkdir(parents=True)
        (args.record / "simulation.json").write_text(report + "\n", encoding="utf8")
        # Only a scored drive ending at the handoff has a valid continuation.
        d["handoff"] = bool(cfg["mode"] == "drive" and result["success"])
        np.savez_compressed(args.record / "record.npz", **d)
        if args.renderer_python and not args.headless:
            from demos.industrial.pull_nail.look import shoot

            from .film import camera

            start = round(TURN * 25) if resume is not None else 0
            print(
                shoot(
                    d,
                    args.record / "film",
                    args.renderer_python,
                    rig=rig(cfg["hz"], cfg["depth"]),
                    view=lambda f: camera(f + start),
                    spp=18,
                )
            )
    return 0


def continue_pull(p, args):
    """Use the drive's parameters and full state together, without a pose reset."""
    if args.config or any(
        getattr(args, k) is not None for k in ("hz", "strength", "depth", "offset")
    ):
        p.error("The drive recording supplies rate, depth and resistance")
    if args.mode not in (None, "pull", "miss"):
        p.error("Choose pull or miss for a recorded drive")
    path = args.from_drive
    if path.is_dir():
        path = path / "record.npz"
    if not path.is_file():
        p.error("Expected a drive-nail record directory or record.npz")
    with np.load(path, allow_pickle=False) as d:
        if not d.get("handoff", False):
            p.error("Expected a successful drive-nail recording at the handoff")
        resume = {
            k: d[k] for k in ("integration", "bore", "initial_depth", "hz", "strength")
        }
    if resume["bore"].shape != (2,) or not all(
        np.isfinite(v).all() for v in resume.values()
    ):
        p.error("Invalid nail state")
    cfg = {
        "hz": int(resume["hz"]),
        "strength": float(resume["strength"]),
        "depth": float(resume["initial_depth"]),
        "mode": args.mode or "pull",
    }
    return run_task(p, args, cfg, resume)


def main(argv=None, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--headless", action="store_true")
    for k in ("record", "config", "renderer-python"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--mode", choices=("drive", "both", "hover"))
    p.add_argument("--hz", type=int, choices=(2000, 4000, 6000))
    for k in ("depth", "strength"):
        p.add_argument("--" + k, type=float)
    a = p.parse_args(argv)
    cfg = yaml.safe_load(get_demo("drive_nail").config_path.read_text("utf8"))
    if a.config:
        extra = yaml.safe_load(a.config.read_text("utf8"))
        if not isinstance(extra, dict) or extra.keys() - cfg.keys():
            p.error("Unknown configuration")
        cfg.update(extra)
    cfg.update({k: getattr(a, k) for k in cfg if getattr(a, k) is not None})
    if (
        cfg["mode"] not in ("drive", "both", "hover")
        or type(cfg["hz"]) is not int
        or cfg["hz"] not in (2000, 4000, 6000)
    ):
        p.error("Invalid mode or rate")
    for key, low, high in (("depth", 7.5, 11.0), ("strength", 0.5, 1.5)):
        if type(cfg[key]) not in (float, int) or not low <= cfg[key] <= high:
            p.error(f"{key} must be in [{low},{high}]")
    return run_task(p, a, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
