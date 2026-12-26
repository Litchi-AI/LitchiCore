"""Ladle, spread, cook and season jianbing on a round griddle."""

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
    p.add_argument("--sequence", choices=["full", "spread"], default="full")
    p.add_argument("--config", type=Path)
    p.add_argument("--headless", action="store_true")
    p.add_argument(
        "--control",
        choices=[
            "default",
            "high",
            "open",
            "no-relief",
            "level",
            "miss",
            "no-sprinkle",
        ],
        default="default",
    )
    for key in ("hz", "rate", "n"):
        p.add_argument("--" + key, type=int)
    for key in ("plate-c", "viscosity", "ml", "diffusivity"):
        p.add_argument("--" + key, type=float)
    p.add_argument(
        "--view", choices=["contact", "wide", "ego", "top"], default="contact"
    )
    p.add_argument("--renderer-python", type=Path)
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--record", type=Path)
    dest.add_argument("--out", type=Path)
    opt = p.parse_args(argv)
    cfg = yaml.safe_load(get_demo("jianbing").config_path.read_text("utf8"))
    if opt.config:
        patch = yaml.safe_load(opt.config.read_text("utf8"))
        if not isinstance(patch, dict) or patch.keys() - cfg.keys():
            p.error("Expected known configuration keys")
        cfg.update(patch)
    cfg.update({key: getattr(opt, key) for key in cfg if getattr(opt, key) is not None})
    hz, rate, n = cfg["hz"], cfg["rate"], cfg["n"]
    if any(type(x) is not int for x in (hz, rate, n)):
        p.error("Choose integer simulation rates and grid size")
    if not (
        3000 <= hz <= 12000 and rate in (1000, 1500, 2000, 3000) and hz % rate == 0
    ):
        p.error(
            "Choose a 1000, 1500, 2000 or 3000 Hz film rate dividing a 3000 to 12000 Hz arm rate"
        )
    if not 128 <= n <= 192 or (n > 144 and rate < 2000):
        p.error("Choose 128 to 192 cells per axis and at least 2000 Hz above 144 cells")
    for key, lo, hi in [
        ("ml", 65, 105),
        ("viscosity", 0.26, 0.9),
        ("plate_c", 22, 185),
        ("diffusivity", 0, 2e-5),
    ]:
        if type(cfg[key]) not in (float, int) or not lo <= cfg[key] <= hi:
            p.error(f"Choose {key} in [{lo},{hi}]")
    out = opt.record or opt.out
    if out and out.exists():
        p.error("Choose a new output directory")
    if opt.sequence == "full":
        from .full import make_meal

        if opt.view not in ("contact", "wide"):
            p.error("Use contact or wide for the complete meal")
        if opt.ml is not None or cfg["ml"] != 92.0:
            p.error(
                "Ladle capacity determines volume. Use --sequence spread for a pre-portioned mound"
            )
        if out is None:
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                make_meal(Path(tmp) / "episode", cfg, opt.control)
        else:
            make_meal(out, cfg, opt.control)
            if opt.out and not opt.headless:
                from .sequence import movie as full_movie

                print(full_movie(out, opt.view, opt.renderer_python))
        return 0
    if opt.control in ("miss", "level", "no-sprinkle"):
        p.error("This control requires the full sequence")
    d = simulate(**cfg, control=opt.control)
    msg = json.dumps(evaluate(d), indent=2, allow_nan=False)
    print(msg)
    if out:
        out.mkdir(parents=True)
        np.savez_compressed(out / "record.npz", **d)
        (out / "simulation.json").write_text(msg + "\n", encoding="utf8")
    if opt.out and not opt.headless:
        from .visual import movie

        print(movie(out, opt.view, opt.renderer_python))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
