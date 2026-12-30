"""Capture and render the solved banana shell through OVRTX."""

import argparse
from functools import partial
from pathlib import Path

from litchisim.render.ovrtx.native_capture import NativeCapture, main

from .scene import build

if __name__ == "__main__":
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--dynamic", action="store_true", help="coupled Panda/Sharpa workcell, world zero")
    args, remaining = selection.parse_known_args()

    def setup(cfg):
        if args.dynamic:
            cfg["robot"]["dynamic"] = True
        return build(cfg)

    if "--help" in remaining or "-h" in remaining:
        selection.print_help()
    main(
        setup,
        Path(__file__).resolve().parents[3] / "configs/banana.yaml",
        argv=remaining,
        capture_type=partial(NativeCapture, physics="Warp cohesive XPBD shell"),
    )
