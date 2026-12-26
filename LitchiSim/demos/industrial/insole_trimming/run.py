"""Trim the toe contour in successive strokes with two articulated hands."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.core.demo_registry import get_demo

from .measure import simulate
from .verify import evaluate


def settings(parser, override):
    path = get_demo("insole-trimming").config_path
    defaults = yaml.safe_load(path.read_text(encoding="utf-8"))
    if override is not None:
        values = yaml.safe_load(override.read_text(encoding="utf-8"))
        if not isinstance(values, dict) or values.keys() - defaults.keys():
            parser.error("Expected a mapping with known configuration keys")
        defaults.update(values)
    for name, value in defaults.items():
        if type(value) not in (int, float) or not np.isfinite(float(value)):
            parser.error(f"Expected a finite number for {name}")
    if type(defaults["hz"]) is not int:
        parser.error("Expected an integer for hz")
    return defaults


def main(argv=None, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--headless", action="store_true", help="Skip OVRTX rendering")
    folder = p.add_mutually_exclusive_group()
    folder.add_argument(
        "--record",
        type=Path,
        help="New directory for the solved states and measurements",
    )
    folder.add_argument(
        "--out", type=Path, help="Record and render with OVRTX in a new directory"
    )
    p.add_argument("--renderer-python", type=Path, help="Python interpreter with OVRTX")
    p.add_argument(
        "--view",
        choices=("paired", "contact", "wide", "ego"),
        default="paired",
        help="Camera to render with --out",
    )
    p.add_argument("--config", type=Path)
    p.add_argument("--hz", type=int)
    p.add_argument("--shift-m", type=float, help="Lateral offset of the initial insole")
    p.add_argument("--strength-pa", type=float, help="Nominal shear strength")
    p.add_argument(
        "--control",
        choices=("default", "open-left", "drop", "no-squeeze"),
        default="default",
    )
    opt = p.parse_args(argv)
    cfg = settings(p, opt.config)
    hz = opt.hz if opt.hz is not None else cfg["hz"]
    shift = opt.shift_m if opt.shift_m is not None else cfg["shift_m"]
    strength = (
        opt.strength_pa if opt.strength_pa is not None else cfg["shear_strength_pa"]
    )
    if (
        hz < 1000
        or hz % 100
        or not abs(shift) <= 0.03
        or not np.isfinite(strength)
        or strength <= 0
    ):
        p.error(
            "Use a multiple of 100 Hz at least 1000 Hz, a shift within 30 mm and positive finite strength"
        )
    output = opt.out or opt.record
    if output and output.exists():
        p.error("Choose a new output directory")
    record, report = simulate(opt.control, strength, shift, 1 / hz)
    checks = evaluate(record)
    report.update(
        success=all(checks.values()),
        checks=checks,
        fps=50,
        backend="Newton SolverMuJoCo (CUDA)",
    )
    payload = json.dumps(report, indent=2, allow_nan=False)
    print(payload)
    if output:
        output.mkdir(exist_ok=False, parents=True)
        np.savez_compressed(output / "record.npz", **record)
        (output / "simulation.json").write_text(payload + "\n", encoding="utf8")
    if opt.out and not opt.headless:
        from .visual import movie

        movie(output, opt.renderer_python, opt.view)
    return 0


if __name__ == "__main__":
    main()
