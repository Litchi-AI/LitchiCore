"""Receive a loose rose, guide the cut end between two stems and let go."""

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
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--record", type=Path)
    dest.add_argument("--out", type=Path)
    p.add_argument(
        "--control",
        choices=["default", "open", "drop", "miss", "idle"],
        default="default",
    )
    p.add_argument("--hz", type=int)
    p.add_argument("--young-pa", type=float)
    p.add_argument(
        "--blade-stiffness",
        dest="scale",
        type=float,
        help="Multiplier for petal, sepal and leaf bending stiffness",
    )
    p.add_argument("--renderer-python", type=Path)
    p.add_argument(
        "--view", choices=["contact", "wide", "ego", "detail"], default="contact"
    )
    opt = p.parse_args(argv)
    cfg = yaml.safe_load(get_demo("flower-arranging").config_path.read_text("utf8"))
    if opt.config:
        patch = yaml.safe_load(opt.config.read_text("utf8"))
        if not isinstance(patch, dict) or patch.keys() - cfg.keys():
            p.error("Expected known configuration keys")
        cfg.update(patch)
    cfg.update({k: getattr(opt, k) for k in cfg if getattr(opt, k) is not None})
    hz = cfg["hz"]
    if type(hz) != int or hz % 100 or not 2000 <= hz <= 10000:
        p.error("Use a multiple of 100 in [2000, 10000] Hz")
    if not 70e6 <= cfg["young_pa"] <= 260e6:
        p.error("Choose a stem modulus between 70 and 260 MPa")
    if not 0.5 <= cfg["scale"] <= 2.5:
        p.error("Choose a floral stiffness multiplier between 0.5 and 2.5")
    out = opt.record or opt.out
    if out and out.exists():
        p.error("Choose a new output directory")
    data = simulate(**cfg, control=opt.control)
    msg = json.dumps(evaluate(data), indent=2, allow_nan=False)
    print(msg)
    if out:
        out.mkdir(parents=True)
        np.savez_compressed(out / "record.npz", **data)
        (out / "simulation.json").write_text(msg + "\n", encoding="utf8")
    if opt.out and not opt.headless:
        from .visual import movie

        print(movie(out, opt.view, opt.renderer_python))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
