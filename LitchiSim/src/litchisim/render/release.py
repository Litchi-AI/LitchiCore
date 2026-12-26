"""Solve maintained demo tasks and render their native Newton output."""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
from typing import Sequence

TASKS = ("banana", "lychee", "tea", "granular_bag")


def main(demo: str | None = None, argv: Sequence[str] | None = None,
         *, prog: str | None = None) -> int:
    if demo is None:
        parser = argparse.ArgumentParser(prog=prog, description=__doc__)
        parser.add_argument("demo", choices=TASKS)
        args, remainder = parser.parse_known_args(argv)
        demo = args.demo
    else:
        remainder = argv
    demo = demo.replace("-", "_")
    if demo not in TASKS:
        raise ValueError(f"unknown native rendering task: {demo}")
    if demo == "granular_bag":
        from demos.laboratory.granular_bag.resimulate import main as simulate
        simulate(remainder, prog=prog)
    else:
        from litchisim.core.demo_registry import repository_root
        from litchisim.render.ovrtx.native_capture import main as capture
        builder = import_module(f"demos.food.{demo}.scene").build
        capture(builder, repository_root()/"configs"/f"{demo}.yaml", remainder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
