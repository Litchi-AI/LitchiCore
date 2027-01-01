"""Break a piggy bank with a mallet held by a Sharpa Wave hand."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.core.demo_registry import get_demo

from .simulate import evaluate, simulate


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--headless", action="store_true")
    for flag in ("config", "record", "renderer-python"):
        parser.add_argument("--" + flag, type=Path)
    modes = ("break", "tap", "hover")
    parser.add_argument("--mode", choices=modes)
    parser.add_argument("--strength", type=float)
    parser.add_argument(
        "--seed", type=int, help="Ceramic microstructure seed (random when omitted)"
    )
    parser.add_argument(
        "--offset-mm", type=float, help="Lateral offset of the swing in mm"
    )
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(get_demo("piggy_bank").config_path.read_text("utf8"))
    if args.config:
        extra = yaml.safe_load(args.config.read_text("utf8"))
        if not isinstance(extra, dict) or extra.keys() - cfg.keys():
            parser.error("Invalid configuration keys")
        cfg.update(extra)
    for k in ("mode", "strength", "seed", "offset_mm"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if (
        cfg["mode"] not in modes
        or type(cfg["hz"]) != int
        or cfg["hz"] != 6000
        or type(cfg["strength"]) not in (int, float)
        or not 0.8 <= cfg["strength"] <= 2.0
    ):
        parser.error("Choose a supported stroke, 6000 Hz and a strength in [0.8,2]")
    if args.renderer_python and not args.record:
        parser.error("Rendering requires --record")
    if args.record and args.record.exists():
        parser.error("Choose a fresh output directory")
    if cfg["seed"] is not None and (
        type(cfg["seed"]) != int or not 0 <= cfg["seed"] < 2**32
    ):
        parser.error("Supply an unsigned 32-bit seed")
    if type(cfg["offset_mm"]) not in (int, float) or not -16 <= cfg["offset_mm"] <= 16:
        parser.error("Choose a lateral offset in [-16,16] mm")
    data = simulate(**cfg)
    cfg["seed"] = int(data["seed"])
    metrics = evaluate(data)
    report = json.dumps({"config": cfg, **metrics}, indent=2, allow_nan=False)
    print(report, flush=True)
    if args.record:
        args.record.mkdir(parents=True)
        (args.record / "simulation.json").write_text(report + "\n", encoding="utf8")
        np.savez_compressed(args.record / "record.npz", **data)
        if args.renderer_python and not args.headless:
            from .look import shoot

            print(shoot(data, args.record / "film", args.renderer_python, spp=128))
    return 0 if metrics["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
