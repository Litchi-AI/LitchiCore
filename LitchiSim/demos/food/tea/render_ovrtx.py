"""Capture the native tea episode and photograph its measured surfaces."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
from litchisim.render.ovrtx.native_capture import NativeCapture, main
from litchisim.render.ovrtx.stage import render_usd

from .scene import build


# Start frame at 25 Hz, eye, aim, focus, full-frame lens (mm), aperture.
SHOTS = [
    (0, (-.045, -.49, .391), (.021, .018, .124), (.046, .065, .157), 46, 7.1),
    (85, (-.536, -1.54, .034), (-.102, -.028, .117), (-.18, -.052, .09), 42, 2.6),
    (168, (.224, -.645, .548), (-.065, .019, .218), (-.047, 0, .158), 43, 5.2),
    (241, (.147, -.213, .63), (-.017, .005, .101), (-.026, 0, .07), 55, 14),
    (334, (.023, -1.48, .078), (-.09, -.022, .115), (-.12, -.024, .145), 42, 3.2),
    (411, (.233, -.587, .451), (-.049, .015, .122), (0, 0, .156), 44, 5.6),
]


def compose(source: Path, folder: Path):
    """Put the set and finishing layer above the original calibrated camera and simulation."""
    from pxr import Usd
    from litchisim.render.ovrtx.film import film_camera, new_stage
    from .tearoom import dress, lights

    folder.mkdir(exist_ok=True, parents=True)
    source = source.resolve()
    path = folder.resolve() / "presentation.usda"
    measured = Usd.Stage.Open(str(source))
    fps = measured.GetTimeCodesPerSecond()
    count = int(measured.GetEndTimeCode()) + 1
    stage = new_stage(path, frames=count, fps=fps)
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(source, path.parent)]
    cut = np.searchsorted([s[0] for s in SHOTS], np.arange(count) * 25 / fps, side="right") - 1
    film_camera(stage, "/World/ReleaseCamera", *[np.asarray(a)[cut] for a in list(zip(*SHOTS))[1:]])
    dress(stage, source.parent, path.parent)
    stage.GetRootLayer().Save()
    # The shared worker disables lights from the source layer.
    env = new_stage(path.with_name("daylight.usda"), fps=fps)
    lights(env)
    env.GetRootLayer().Save()
    return path


def photograph(stage, output, *, start=0, end=None, resolution=(1920, 1080), samples=32, **options):
    from pxr import Usd

    recording = Usd.Stage.Open(str(stage))
    return render_usd(
        stage, output, start=start, end=int(recording.GetEndTimeCode()) if end is None else end,
        fps=recording.GetTimeCodesPerSecond(), resolution=resolution, samples=samples,
        environment=stage.with_name("daylight.usda"), studio_lights=False,
        path_tracing_caches=False, texture_streaming=False, **options,
    )


class TeaCapture(NativeCapture):
    def export_animation(self, fps):
        source = super().export_animation(fps)
        return compose(source, source.parent)


def _cli(argv=None):
    # Keep native simulation, verification, capture and option validation in one place.
    argv = sys.argv[1:] if argv is None else argv
    config = Path(__file__).resolve().parents[3] / "configs/tea.yaml"
    main(build, config, [*argv, "--capture-only"], capture_type=TeaCapture)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--render-device")
    parser.add_argument("--python", type=Path)
    parser.add_argument("--oidn-library", type=Path)
    args, _ = parser.parse_known_args(argv)
    if not args.capture_only:
        out = args.out.expanduser().resolve()
        print(photograph(
            out / "bundle/presentation.usda", out / "render", resolution=(args.width, args.height), samples=args.samples,
            device=args.render_device or (args.device if args.device.startswith("cuda:") else "cuda:0"),
            python=args.python, oidn_library=args.oidn_library,
            denoise=args.denoise and args.oidn_library is None,
        ), flush=True)


if __name__ == "__main__":
    _cli()
