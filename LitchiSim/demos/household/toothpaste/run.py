"""Squeeze a controlled ribbon of toothpaste onto a hand-held toothbrush."""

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
    parser.add_argument("--offline-reference", action="store_true",
                        help="run the original multi-pass host controller with CUDA rigid and MPM solvers")
    parser.add_argument("--renderer-python", type=Path)
    parser.add_argument(
        "--view", choices=["paired", "contact", "wide", "nozzle"], default="contact"
    )
    parser.add_argument(
        "--control",
        choices=["default", "high", "no-squeeze", "miss", "tilt", "shake"],
        default="default",
    )
    parser.add_argument("--hz", type=int)
    parser.add_argument("--material-hz", type=int)
    parser.add_argument("--cell-m", type=float)
    parser.add_argument("--shift-m", type=float)
    parser.add_argument("--viscosity", type=float)
    parser.add_argument("--young-pa", type=float)
    parser.add_argument("--cohesion-n-m", type=float)
    opt = parser.parse_args(argv)
    cfg = yaml.safe_load(get_demo("toothpaste").config_path.read_text("utf8"))
    if opt.config:
        values = yaml.safe_load(opt.config.read_text("utf8"))
        if not isinstance(values, dict) or values.keys() - cfg.keys():
            parser.error("Expected a mapping with known configuration keys")
        cfg.update(values)
    cfg.update({key: getattr(opt, key) for key in cfg if getattr(opt, key) is not None})
    hz, shift, visc = cfg["hz"], cfg["shift_m"], cfg["viscosity"]
    if type(hz) is not int or hz < 2000 or hz % 100:
        parser.error("Choose a multiple of 100 Hz at or above 2000")
    if type(shift) not in (float, int) or not abs(shift) <= 0.008:
        parser.error("Use an axial shift within 8 mm")
    if type(visc) not in (float, int) or not 8 <= visc <= 40:
        parser.error("Choose a plastic viscosity from 8 to 40 Pa s")
    if (
        type(cfg["material_hz"]) is not int
        or cfg["material_hz"] < 400
        or cfg["material_hz"] % 200
    ):
        parser.error(
            "Use a material step frequency divisible by 200, starting at 400 Hz"
        )
    if (
        type(cfg["cell_m"]) not in (int, float)
        or not 0.00065 <= cfg["cell_m"] <= 0.0011
    ):
        parser.error("Choose a material cell width in [0.65,1.1] mm")
    young = cfg["young_pa"]
    gamma = cfg["cohesion_n_m"]
    if type(young) not in (float, int) or not 0.9e9 <= young <= 10.0e9:
        parser.error("Use a filament modulus in [0.9,10] GPa")
    if type(gamma) not in (float, int) or not 0.0 <= gamma <= 0.10:
        parser.error("Use a cohesion scale in [0,0.10] N/m")
    folder = opt.record or opt.out
    if folder and folder.exists():
        parser.error("Choose a new recording directory")
    if opt.offline_reference:
        record = simulate(**cfg, control=opt.control)
    else:
        from .online_material import OnlinePaste

        scene = OnlinePaste(**cfg, control=opt.control)
        for _ in range(scene.rig.bins):
            scene.step()
        record = scene.record()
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
