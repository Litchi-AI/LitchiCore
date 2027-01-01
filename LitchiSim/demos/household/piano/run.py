"""Play a two-part Beethoven theme on a full-size 88-note digital piano."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.core.demo_registry import get_demo

from .simulate import simulate
from .sound import mux, write
from .verify import evaluate


def main(argv=None, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--renderer-python", type=Path)
    p.add_argument("--view", choices=("performance", "wide"), default="performance")
    p.add_argument("--hz", type=int, choices=(2000, 4000))
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--out", type=Path)
    dest.add_argument("--record", type=Path)
    for key in ("depth-mm", "lift-mm", "shift-mm"):
        p.add_argument("--" + key, type=float)
    opt = p.parse_args(argv)
    cfg = yaml.safe_load(get_demo("piano").config_path.read_text("utf8"))
    if opt.config:
        patch = yaml.safe_load(opt.config.read_text("utf8"))
        if not isinstance(patch, dict) or patch.keys() - cfg.keys():
            p.error("Unsupported settings")
        cfg.update(patch)
    cfg.update({k: getattr(opt, k) for k in cfg if getattr(opt, k) is not None})
    if type(cfg["hz"]) is not int or cfg["hz"] not in (2000, 4000):
        p.error("Choose 2000 or 4000 Hz")
    for k, lo, hi in [
        ("depth_mm", 2.0, 10.0),
        ("lift_mm", 0.0, 25.0),
        ("shift_mm", -20.0, 20.0),
    ]:
        if type(cfg[k]) not in (int, float) or not lo <= cfg[k] <= hi:
            p.error(f"{k} must lie in [{lo}, {hi}]")
    dest = opt.out or opt.record
    if dest and dest.exists():
        p.error("Use a fresh directory")
    d = simulate(cfg["hz"], cfg["depth_mm"], cfg["lift_mm"], cfg["shift_mm"] * 0.001)
    report = evaluate(d)
    print(
        json.dumps({k: v for k, v in report.items() if k != "events"}, indent=2),
        flush=True,
    )
    if dest:
        dest.mkdir(parents=True)
        (dest / "simulation.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        np.savez_compressed(
            dest / "record.npz", **{k: v for k, v in d.items() if k != "extra"}
        )
        track = write(dest, d)
        if opt.out and not opt.headless:
            from .look import shoot

            view = "Wide" if opt.view == "wide" else "ReleaseCamera"
            movie = shoot(
                d, dest / "film", opt.renderer_python, width=1920, spp=32, view=view
            )
            print(mux(movie, track))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
