"""Capture and render the solved banana shell through OVRTX.

Use --dynamic --width 1920 --height 1080 --samples 32 for the upright film.
The default prescribed benchmark retains its native views. A render adds
bundle/presentation/kitchen.usdc and local maps beside the native recording.
"""

import argparse
import os
from functools import partial
from pathlib import Path

from litchisim.render.ovrtx.native_capture import NativeCapture, main

from .scene import build


def _cli():
    # NativeCapture owns the episode. Add the look only to the presentation
    # path, keeping capture-only and explicitly supplied environments intact.
    render = None

    class _KitchenCapture(NativeCapture):
        def export_animation(self, fps):
            episode = super().export_animation(fps)
            if render is not None:
                from .kitchen import environment

                layer = environment(episode, self.out_dir / "presentation")
                root = Path(__file__).resolve().parents[3]
                render.setdefault("ovrtx", {})["environment"] = os.path.relpath(layer, root)
            return episode

    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--dynamic", action="store_true", help="coupled Panda/Sharpa workcell, world zero")
    args, remaining = selection.parse_known_args()

    def setup(cfg):
        nonlocal render
        if args.dynamic:
            cfg["robot"]["dynamic"] = True
        if ("--capture-only" not in remaining and cfg["render"].get("prep_station")
                and not cfg["grip"].get("virtual_pads")
                and not cfg["render"].get("ovrtx", {}).get("environment")):
            render = cfg["render"]
        return build(cfg)

    if "--help" in remaining or "-h" in remaining:
        selection.print_help()
    main(
        setup,
        Path(__file__).resolve().parents[3] / "configs/banana.yaml",
        argv=remaining,
        capture_type=partial(_KitchenCapture, physics="Warp cohesive XPBD shell"),
    )


if __name__ == "__main__":
    _cli()
