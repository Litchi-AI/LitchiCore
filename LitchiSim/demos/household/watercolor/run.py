"""Paint a flower and butterfly on loose paper with a hand-held brush."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.core.demo_registry import get_demo

from .color import color
from .simulate import rigid
from .verify import evaluate
from .wash import SOURCE_DEPTH, paint


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--headless", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", type=Path)
    mode.add_argument("--out", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--view", choices=["contact", "wide", "ego"], default="contact")
    parser.add_argument("--renderer-python", type=Path)
    parser.add_argument("--pattern", choices=["garden", "swatch"], default="garden")
    parser.add_argument("--pan-depth-m", type=float, default=SOURCE_DEPTH)
    parser.add_argument(
        "--control",
        choices=[
            "default",
            "dry",
            "high",
            "miss",
            "light",
            "open",
            "violet",
            "no-blot",
            "no-reload",
        ],
        default="default",
    )
    parser.add_argument("--hz", type=int)
    parser.add_argument("--film-hz", type=int)
    parser.add_argument("--young-pa", type=float)
    opt = parser.parse_args(argv)
    cfg = yaml.safe_load(get_demo("watercolor").config_path.read_text("utf8"))
    if opt.config:
        patch = yaml.safe_load(opt.config.read_text("utf8"))
        if not isinstance(patch, dict) or patch.keys() - cfg.keys():
            parser.error("Expected known configuration keys")
        cfg.update(patch)
    cfg.update({k: getattr(opt, k) for k in cfg if getattr(opt, k) is not None})
    hz, film = cfg["hz"], cfg["film_hz"]
    if (
        type(hz) != int
        or type(film) != int
        or hz < 2000
        or film < 200
        or hz % film
        or film % 100
    ):
        parser.error(
            "Choose a multiple of 100 Hz for film and an integer multiple of it at or above 2000 Hz for rigid motion"
        )
    if not 0.5e9 <= cfg["young_pa"] <= 5e9:
        parser.error("Use a filament modulus between 0.5 and 5 GPa")
    folder = opt.record or opt.out
    if folder and folder.exists():
        parser.error("Choose a new destination")
    if not 0.0 <= opt.pan_depth_m <= 0.0004:
        parser.error("Choose a wet depth from 0 to 0.4 mm")
    if opt.pattern == "swatch":
        if opt.control in ("no-blot", "no-reload") or opt.pan_depth_m != SOURCE_DEPTH:
            parser.error("Reload, blotting and wet depth apply to the garden study")
    elif opt.control == "violet":
        parser.error("Use --pattern swatch for the alternate violet swatch")
    data = rigid(**cfg, control=opt.control, pattern=opt.pattern)
    if opt.pattern == "garden":
        data["pan_depth_m"] = 0.0 if opt.control == "dry" else opt.pan_depth_m
        data.update(paint(data, opt.pan_depth_m))
    else:
        data.update(color(data))
    result = json.dumps(evaluate(data), indent=2)
    print(result)
    if folder:
        folder.mkdir(parents=True)
        np.savez_compressed(folder / "record.npz", **data)
        (folder / "simulation.json").write_text(result + "\n", encoding="utf8")
    if opt.out and not opt.headless:
        from .visual import movie

        print(movie(folder, opt.view, opt.renderer_python))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
