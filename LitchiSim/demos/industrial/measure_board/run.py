"""Measure and mark a board with a spring tape and a pencil."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.core.demo_registry import get_demo

from .simulate import evaluate, simulate


def main(argv=None, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--record", type=Path)
    p.add_argument("--renderer-python", type=Path)
    p.add_argument("--mode", choices=("mark", "hover", "open", "idle", "high"))
    p.add_argument("--hz", type=int, choices=(2000, 4000))
    for key in ("goal", "spring", "rigidity", "offset"):
        p.add_argument("--" + key, type=float)
    a = p.parse_args(argv)
    cfg = yaml.safe_load(get_demo("measure_board").config_path.read_text("utf8"))
    if a.config:
        extra = yaml.safe_load(a.config.read_text("utf8"))
        if not isinstance(extra, dict) or extra.keys() - cfg.keys():
            p.error("Unknown configuration")
        cfg.update(extra)
    cfg.update({k: getattr(a, k) for k in cfg if getattr(a, k) is not None})
    if cfg["hz"] not in (2000, 4000) or cfg["mode"] not in (
        "mark",
        "open",
        "idle",
        "high",
        "hover",
    ):
        p.error("Invalid rate or control mode")
    for k, lo, hi in [
        ("rigidity", 0.012, 0.085),
        ("spring", 0.0, 1.5),
        ("goal", 175.0, 215.0),
        ("offset", -10.0, 0.0),
    ]:
        if not lo <= cfg[k] <= hi:
            p.error(f"{k} must be in [{lo},{hi}]")
    if a.record and a.record.exists():
        p.error("Choose a fresh destination")
    if a.renderer_python and not a.record:
        p.error("Supply --record for rendering")
    d = simulate(**cfg)
    report = json.dumps(dict(config=cfg, **evaluate(d)), indent=2, allow_nan=False)
    print(report, flush=True)
    if a.record:
        a.record.mkdir(parents=True)
        (a.record / "simulation.json").write_text(report + "\n", encoding="utf8")
        np.savez_compressed(a.record / "record.npz", **d)
        if a.renderer_python and not a.headless:
            from .look import shoot

            print(shoot(d, a.record / "film", a.renderer_python))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
