"""Render the free utensil, hand and compliant pancake skins from the same step."""

from functools import partial
from pathlib import Path

from litchisim.render.ovrtx.native_capture import NativeCapture, main

from .scene import build

if __name__ == "__main__":
    main(
        build,
        Path(__file__).resolve().parents[3] / "configs/flip_a_pancake.yaml",
        default_device="cpu",
        media_stem="flip-a-pancake",
        camera_from_output=True,
        capture_type=partial(NativeCapture, physics="MuJoCo contact and compliant radial strips"),
    )
