"""Render the native two-way cloth and finger simulation."""

from functools import partial
from litchisim.render.ovrtx.native_capture import NativeCapture, main
from .scene import build
from .run import DEFAULT_CONFIG

if __name__ == "__main__":
    main(
        build,
        DEFAULT_CONFIG,
        default_device="cpu",
        media_stem="hang-a-hand-towel",
        camera_from_output=True,
        capture_type=partial(
            NativeCapture, physics="MuJoCo flex and articulated hands"
        ),
    )
