"""Dip a dry sponge in a bowl, wring it twice and put it back."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.core.demo_registry import get_demo

from .simulate import simulate
from .verify import evaluate


def main(argv=None, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--renderer-python", type=Path)
    p.add_argument("--mode", choices=("wring", "miss", "carry", "idle"))
    p.add_argument("--depth", type=float, help="Starting water depth in metres")
    p.add_argument(
        "--wet-ratio", type=float, help="Saturated to dry skeleton stiffness ratio"
    )
    p.add_argument("--wet-friction", type=float, help="Fully wet sliding coefficient")
    p.add_argument(
        "--carry-bias",
        type=float,
        help="Extra finger closure for transport after the dip",
    )
    p.add_argument("--hz", type=int, choices=(2000, 4000))
    p.add_argument(
        "--crush", type=float, help="Finger closure in calibrated grip increments"
    )
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--record", type=Path)
    dest.add_argument("--out", type=Path)
    opt = p.parse_args(argv)
    cfg = yaml.safe_load(get_demo("wring_sponge").config_path.read_text("utf8"))
    defaults = cfg.copy()
    if opt.config:
        extra = yaml.safe_load(opt.config.read_text("utf8"))
        if not isinstance(extra, dict) or extra.keys() - cfg.keys():
            p.error("Unsupported settings")
        cfg.update(extra)
    cfg.update({k: getattr(opt, k) for k in cfg if getattr(opt, k) is not None})
    if (
        cfg["mode"] not in ("wring", "miss", "carry", "idle")
        or cfg["hz"] not in (2000, 4000)
        or type(cfg["hz"]) is not int
    ):
        p.error("Invalid control mode or integration frequency")
    if type(cfg["crush"]) not in (int, float) or not 0.0 <= cfg["crush"] <= 1.35:
        p.error("Closure must be in [0,1.35]")
    if type(cfg["depth"]) not in (int, float) or not 0.0 <= cfg["depth"] <= 0.05:
        p.error("Depth must be in [0,0.05] metres")
    for key in ("wet_ratio", "wet_friction"):
        if type(cfg[key]) not in (int, float) or not 0.0 < cfg[key] <= 2.0:
            p.error(f"Expected {key} in (0,2]")
    if (
        type(cfg["carry_bias"]) not in (int, float)
        or not 0.0 <= cfg["carry_bias"] <= 0.50
    ):
        p.error("Expected carry_bias in [0,0.5]")
    folder = opt.out or opt.record
    if folder and folder.exists():
        p.error("Choose a fresh destination")
    if opt.out and not opt.headless and not opt.renderer_python:
        p.error("Provide --renderer-python for OVRTX")
    d = simulate(**cfg)
    report = dict(config=cfg, **evaluate(d))
    summary = json.dumps(report, indent=2, allow_nan=False)
    print(summary, flush=True)
    if folder:
        folder.mkdir(parents=True)
        (folder / "simulation.json").write_text(summary + "\n", encoding="utf8")
        np.savez_compressed(folder / "record.npz", **d)
        if opt.out and not opt.headless:
            from .look import shoot

            print(shoot(d, folder / "film", opt.renderer_python))
    # Empty basins, altered grip settings and other controls may fail by design.
    if cfg == defaults and not report["success"]:
        raise SystemExit("Sponge wringing failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
