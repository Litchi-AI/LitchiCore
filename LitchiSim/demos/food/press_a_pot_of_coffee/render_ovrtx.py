"""Capture the contact-driven tilt and the evolving liquid surfaces."""
from pathlib import Path

from litchisim.render.ovrtx.native_capture import main, NativeCapture
from .scene import build


class PressCapture(NativeCapture):
    def __init__(self, out, fps):
        super().__init__(out, fps, physics="MuJoCo Warp")


if __name__ == "__main__":
    main(build, Path(__file__).resolve().parents[3] / "configs/press_a_pot_of_coffee.yaml",
         capture_type=PressCapture, media_stem="press-a-pot-of-coffee", camera_from_output=True)
