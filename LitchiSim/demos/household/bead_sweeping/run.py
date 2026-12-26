"""Sweep loose craft beads into a hand-held dustpan and lift the load."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.core.demo_registry import get_demo

from .simulate import simulate


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--headless", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", type=Path)
    mode.add_argument("--out", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--renderer-python", type=Path)
    parser.add_argument(
        "--view", choices=["paired", "contact", "wide", "edge"], default="contact"
    )
    parser.add_argument(
        "--control", choices=["default", "high", "open-left"], default="default"
    )
    parser.add_argument("--hz", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--young-pa", type=float)
    opt = parser.parse_args(argv)
    cfg = yaml.safe_load(get_demo("bead-sweeping").config_path.read_text("utf8"))
    if opt.config:
        values = yaml.safe_load(opt.config.read_text("utf8"))
        if not isinstance(values, dict) or values.keys() - cfg.keys():
            parser.error("Expected a mapping with known configuration keys")
        cfg.update(values)
    cfg.update({key: getattr(opt, key) for key in cfg if getattr(opt, key) is not None})
    hz, seed, young = cfg["hz"], cfg["seed"], cfg["young_pa"]
    if type(hz) is not int or hz < 1600 or hz % 100:
        parser.error("Choose a multiple of 100 Hz at or above 1600")
    if type(seed) is not int or not 0 <= seed < 2**32:
        parser.error("Use an unsigned 32-bit scatter seed")
    if type(young) not in (float, int) or not 1e9 <= young <= 4e9:
        parser.error("Choose a filament modulus between 1 and 4 GPa")
    folder = opt.record or opt.out
    if folder and folder.exists():
        parser.error("Choose a new recording directory")
    record = simulate(**cfg, control=opt.control)
    if folder:
        folder.mkdir(parents=True)
        np.savez_compressed(folder / "record.npz", **record)
    from .verify import evaluate

    payload = json.dumps(evaluate(record), indent=2, allow_nan=False)
    print(payload, flush=True)
    if folder:
        (folder / "simulation.json").write_text(payload + "\n", encoding="utf8")
    if opt.out and not opt.headless:
        from .visual import movie

        movie(folder, opt.view, opt.renderer_python)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
