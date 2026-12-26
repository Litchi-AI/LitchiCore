"""Capture a LitchiSim board-wiping run and render it through native OVRTX."""

import argparse
from pathlib import Path


def main(build, config_path, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=config_path)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--samples", type=int, default=32, help="samples per pixel for animated textures")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--device", default="cuda:0", help="OVRTX CUDA device")
    parser.add_argument("--python", type=Path, help="Separate OVRTX worker interpreter")
    args = parser.parse_args(argv)
    resolution = None
    if args.width is not None or args.height is not None:
        if not args.width or not args.height or min(args.width, args.height) < 2 or args.width % 2 or args.height % 2:
            parser.error("--width and --height must both be positive even integers")
        resolution = (args.width, args.height)
    if args.samples < 1:
        parser.error("--samples must be positive")

    from litchisim.engine.runner import main as run

    output = args.out.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite demo output: {output}")
    bundle = output / "bundle"
    runner_args = ["--config", str(args.config), "--frontend", "ovrtx", "--ovrtx-bundle", str(bundle)]
    if args.duration is not None:
        runner_args.extend(["--duration", str(args.duration)])
    run(build, argv=runner_args, default_config=config_path, demo_name=config_path.stem)
    if args.capture_only:
        return

    from litchisim.render.ovrtx import render_bundle_usd

    print(render_bundle_usd(bundle, output / "render", resolution=resolution, samples=args.samples,
                            denoise=True, device=args.device, python=args.python))
