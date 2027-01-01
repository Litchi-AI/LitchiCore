"""Render the free utensil, hand and compliant pancake skins from the same step."""

from functools import partial
from pathlib import Path

from litchisim.render.ovrtx.native_capture import NativeCapture, main

from .scene import build


def _cli():
    # Keep the native capture and verification path. Compose the presentation
    # after export so the recorded camera and simulation can also be inspected.
    settings = {}

    def prepare(cfg):
        settings["render"] = cfg["render"]
        return build(cfg)

    class BreakfastCapture(NativeCapture):
        def export_animation(self, fps):
            from .breakfast import presentation

            source = super().export_animation(fps)
            render = settings["render"]
            options = render.setdefault("ovrtx", {})
            if not options.get("environment"):
                options["environment"] = str(presentation(source, self.out_dir, render["camera"]))
            return source

    main(
        prepare,
        Path(__file__).resolve().parents[3] / "configs/flip_a_pancake.yaml",
        default_device="cpu",
        media_stem="flip-a-pancake",
        camera_from_output=True,
        capture_type=partial(BreakfastCapture, physics="MuJoCo contact and compliant radial strips"),
    )


if __name__ == "__main__":
    _cli()
