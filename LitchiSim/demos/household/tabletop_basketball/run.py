"""Press a spring lever and shoot a miniature basketball."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.core.demo_registry import get_demo

from .evaluation import evaluate
from .simulation import simulate


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--renderer-python", type=Path)
    parser.add_argument("--modulus-gpa", type=float)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--travel-mm", type=float, help="Index command travel below 130 mm, in mm"
    )
    mode.add_argument(
        "--series", action="store_true", help="Play independent 48, 52 and 54 mm trials"
    )
    mode.add_argument(
        "--hover", action="store_true", help="Hold the index above the paddle"
    )
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(get_demo("tabletop_basketball").config_path.read_text("utf8"))
    if args.config:
        extra = yaml.safe_load(args.config.read_text("utf8"))
        if not isinstance(extra, dict) or extra.keys() - cfg.keys():
            parser.error("Invalid configuration keys")
        cfg.update(extra)
    for key in ("travel_mm", "modulus_gpa"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    for key, lo, hi in [("travel_mm", 40, 56), ("modulus_gpa", 120, 205)]:
        if type(cfg[key]) not in (int, float) or not lo <= cfg[key] <= hi:
            parser.error(f"Expected {key} between {lo} and {hi}")
    if args.renderer_python and not args.record:
        parser.error("Rendering requires --record")
    if args.record:
        if args.record.exists():
            parser.error("Choose a fresh recording directory")
        args.record.mkdir(parents=True)
    travels = [48, 52, 54] if args.series else [cfg["travel_mm"]]
    reports = []
    takes = []
    for k, travel in enumerate(travels):
        settings = {**cfg, "travel_mm": travel, "hover": args.hover}
        data, other = simulate(**settings)
        report = {"config": settings, **evaluate(data, other)}
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)
        reports.append(report)
        takes.append(data)
        if args.record:
            np.savez_compressed(args.record / f"take{k}.npz", **data)
    if args.record:
        payload = json.dumps(reports, indent=2, allow_nan=False)
        (args.record / "simulation.json").write_text(payload + "\n", encoding="utf8")
        if args.renderer_python and not args.headless:
            from .film import RELEASE, film

            print(film(takes, args.record / "film", args.renderer_python, **RELEASE))
    return 0 if all(r["valid"] for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
