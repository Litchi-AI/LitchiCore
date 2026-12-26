"""Lift and release one or two steel balls on a Newton's cradle."""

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
    for key in ("config", "record", "renderer-python"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--count", type=int, choices=[1, 2])
    parser.add_argument("--miss", action="store_true", default=None)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(get_demo("newtons_cradle").config_path.read_text("utf8"))
    if args.config:
        extra = yaml.safe_load(args.config.read_text("utf8"))
        if not isinstance(extra, dict) or extra.keys() - cfg.keys():
            parser.error("Invalid configuration keys")
        cfg.update(extra)
    for key in ("count", "miss"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if (
        type(cfg["count"]) != int
        or cfg["count"] not in (1, 2)
        or type(cfg["miss"]) != bool
    ):
        parser.error("Expected count of one or two and a boolean miss flag")
    if args.renderer_python and not args.record:
        parser.error("Rendering requires --record")
    if args.record and args.record.exists():
        parser.error("Choose a fresh recording directory")
    data, other = simulate(**cfg)
    metrics = evaluate(data, other)
    report = json.dumps({"config": cfg, **metrics}, indent=2, allow_nan=False)
    print(report, flush=True)
    if args.record:
        args.record.mkdir(parents=True)
        (args.record / "simulation.json").write_text(report + "\n", encoding="utf8")
        np.savez_compressed(args.record / "record.npz", **data)
        if args.renderer_python and not args.headless:
            from .look import shoot
            from .sound import mix

            print(mix(shoot(data, args.record / "film", args.renderer_python), data))
    return 0 if metrics["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
