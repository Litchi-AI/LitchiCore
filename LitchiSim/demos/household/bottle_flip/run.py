"""Flip a water bottle with a Panda and a Sharpa Wave hand."""

import argparse
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from litchisim.core.demo_registry import get_demo


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(description=__doc__, prog=prog)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--record", type=Path, help="New directory for the trace and physical checks")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--renderer-python", type=Path, help="Python from the OVRTX environment")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument(
        "--no-grasp", action="store_true", help="Execute the swing with open fingers"
    )
    controls.add_argument("--idle", action="store_true", help="Hold the initial posture")
    args = parser.parse_args(argv)
    if args.renderer_python and (args.headless or not args.record):
        parser.error("Use --renderer-python with --record and omit --headless")
    cfg = yaml.safe_load(get_demo("bottle_flip").config_path.read_text("utf8"))
    if args.config:
        extra = yaml.safe_load(args.config.read_text("utf8"))
        if not isinstance(extra, dict) or extra.keys() - cfg.keys():
            parser.error("Unknown configuration keys")
        action = extra.pop("action", {})
        if not isinstance(action, dict) or action.keys() - cfg["action"].keys():
            parser.error("Unknown swing parameters")
        cfg.update(extra)
        cfg["action"].update(action)

    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    if not all(finite(cfg[k]) for k in ("end", "spacing", "mu", "grip")):
        parser.error("Duration, spacing, viscosity and friction must be finite numbers")
    if cfg["mu"] < 0 or cfg["grip"] < 0:
        parser.error("Viscosity and friction must be nonnegative")
    if not isinstance(cfg["base"], list) or len(cfg["base"]) != 2 or not all(map(finite, cfg["base"])):
        parser.error("base must contain two finite arm offsets")
    if not all(map(finite, cfg["action"].values())):
        parser.error("Swing parameters must be finite numbers")
    if any(cfg["action"][k] <= 0 for k in ("wind", "push", "brake", "kick", "spread")):
        parser.error("Swing and finger ramp durations must be positive")
    if not isinstance(cfg["hz"], int) or cfg["hz"] <= 0 or cfg["hz"] % 180:
        parser.error("hz must be a positive multiple of 180")
    if type(cfg["substeps"]) is not int or cfg["substeps"] < 1 or not 0.001 <= cfg["spacing"] <= 0.004:
        parser.error("Provide positive substeps and particle spacing in [0.001, 0.004] m")
    if not 3.87 <= cfg["end"] <= 4.95:
        parser.error("The camera and controller require a duration from 3.87 to 4.95 seconds")
    if args.no_grasp or args.idle:
        cfg["action"]["idle" if args.idle else "no_grasp"] = True
    if not __debug__:
        parser.error("Physical verification requires Python assertions")
    import warp as wp

    from .evaluation import audit
    from .simulation import simulate

    with ExitStack() as stack:
        if args.record:
            out = args.record.absolute()
            if out.exists():
                parser.error("Choose a new recording directory")
            out.mkdir(parents=True)
        else:
            out = Path(stack.enter_context(TemporaryDirectory(prefix="bottle-flip-")))
        with wp.ScopedDevice("cuda:0"):
            simulate(out, **cfg)
        audit(out)
        if args.renderer_python:
            from .film import film

            print(film(out, args.renderer_python))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
