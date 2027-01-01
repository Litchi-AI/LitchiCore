"""Lift two loose markers and peel the elastic loop over their caps."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.core.demo_registry import get_demo

from .scene import simulate
from .verify import evaluate


def main(argv=None, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--headless", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--record", type=Path)
    mode.add_argument("--out", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--renderer-python", type=Path)
    p.add_argument(
        "--view", choices=["desk", "paired", "wide", "contact"], default="desk"
    )
    p.add_argument(
        "--control",
        choices=["default", "no-pinch", "open-left", "fixed-aim"],
        default="default",
    )
    p.add_argument("--hz", type=int)
    p.add_argument("--shift-m", type=float, help="Initial band offset towards the caps")
    opt = p.parse_args(argv)
    cfg = yaml.safe_load(get_demo("marker-unbundling").config_path.read_text("utf8"))
    if opt.config:
        values = yaml.safe_load(opt.config.read_text("utf8"))
        if not isinstance(values, dict) or values.keys() - cfg.keys():
            p.error("Expected a mapping with known configuration keys")
        cfg.update(values)
    hz = opt.hz if opt.hz is not None else cfg["hz"]
    shift = opt.shift_m if opt.shift_m is not None else cfg["band_shift_m"]
    if (
        type(hz) is not int
        or hz < 5000
        or hz % 100
        or type(shift) not in (float, int)
        or not abs(shift) <= 0.012
    ):
        p.error("Use a multiple of 100 Hz at least 5000 Hz and a shift within 12 mm")
    folder = opt.record or opt.out
    if folder and folder.exists():
        p.error("Choose a new recording directory")
    record = simulate(hz, shift, opt.control)
    result = evaluate(record)
    result.update(
        backend="Newton SolverMuJoCo (CUDA)",
        fps=50,
        hz=hz,
        control=opt.control,
        band_shift_m=shift,
    )
    payload = json.dumps(result, indent=2, allow_nan=False)
    print(payload, flush=True)
    if folder:
        folder.mkdir(parents=True)
        np.savez_compressed(folder / "record.npz", **record)
        (folder / "simulation.json").write_text(payload + "\n", encoding="utf8")
    if opt.out and not opt.headless:
        from .visual import movie

        movie(folder, opt.view, opt.renderer_python)
    return 0


if __name__ == "__main__":
    main()
