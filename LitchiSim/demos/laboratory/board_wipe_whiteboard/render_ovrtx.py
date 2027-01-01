"""Render the board_wipe_whiteboard demo with OVRTX."""

import argparse
from pathlib import Path

from .._board_wipe.render_ovrtx import main
from .scene import build


def _render(bundle, output, args, *, environment=None, **options):
    from litchisim.render.ovrtx import load_bundle, render_bundle_usd

    from .meeting_room import environment as make_room

    if environment is None:
        manifest, root = load_bundle(bundle)
        environment = make_room(root, output.parent / "look", range(manifest["frames"]),
                                recorded_camera=args.recorded_camera)
    return render_bundle_usd(
        bundle, output, resolution=(args.width, args.height) if args.width else None,
        samples=args.samples, denoise=True, device=args.device, python=args.python,
        environment=environment, studio_lights=False, path_tracing_caches=False, texture_streaming=False,
        **options,
    )


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--samples", type=int, default=32, help="samples per pixel for animated textures")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--device", default="cuda:0", help="OVRTX CUDA device")
    parser.add_argument("--python", type=Path, help="Separate OVRTX worker interpreter")
    parser.add_argument("--recorded-camera", action="store_true", help="keep the configured single camera")
    return parser


def _cli():
    # Delegate the solve, capture options and validation to the shared entry point.
    args = _parser().parse_args()
    config = Path(__file__).resolve().parents[3] / "configs/board_wipe_whiteboard.yaml"
    capture = ["--out", str(args.out), "--capture-only", "--samples", str(args.samples)]
    for name in ("config", "duration", "width", "height"):
        value = getattr(args, name)
        if value is not None:
            capture.extend([f"--{name}", str(value)])
    main(build, config, argv=capture)
    if not args.capture_only:
        output = args.out.expanduser().resolve()
        print(_render(output / "bundle", output / "render", args))


if __name__ == "__main__":
    _cli()
