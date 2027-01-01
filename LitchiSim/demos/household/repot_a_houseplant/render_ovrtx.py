"""Film the native rigid capture on a potting bench."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from litchisim.core.demo_registry import get_demo
from litchisim.render.finish import encode_frames
from litchisim.render.ovrtx.bundle import load_bundle
from litchisim.render.ovrtx.stage import render_bundle_usd

from .bench import environment

# OVRTX completes one pass of up to 32 paths on moving grains but may restart longer accumulations.
# Each film pixel therefore averages a square of separately traced pixels.
TRACED = 2


def _capture(demo, args):
    from litchisim.engine.runner import main as run

    def build(cfg):
        setup = demo.load_builder()(cfg)
        verify = setup.verify

        def measurements():
            report = verify()
            (args.out / "measurements.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            return report

        setup.verify = measurements
        return setup

    bundle = args.out / "bundle"
    run(build, demo.name, argv=[
        "--config", str(args.config), "--frontend", "ovrtx", "--ovrtx-bundle", str(bundle),
        "--set", f"render.camera.width={args.width}", "--set", f"render.camera.height={args.height}",
    ])
    return bundle


def _film(traced, keep):
    if keep:
        keep.mkdir()
    for path in sorted(traced.glob("*.png")):
        image = Image.open(path).convert("RGB").reduce(TRACED)
        if keep:
            image.save(keep / path.name, compress_level=1)
        yield np.asarray(image)


def main(name, argv=None):
    demo = get_demo(name)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=demo.config_path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--samples", type=int, default=32, help="Paths per traced pixel; four make one film pixel")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--python", type=Path)
    parser.add_argument("--bundle", type=Path, help="Replay a previous native OVRTX capture")
    parser.add_argument("--start", type=int, default=0, help="First source frame")
    parser.add_argument("--end", type=int, help="Last source frame, inclusive")
    parser.add_argument("--reference-camera", action="store_true", help="Use the captured camera")
    parser.add_argument("--png", action="store_true", help="Keep the film frames under frames")
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.samples) < 1 or args.width % 2 or args.height % 2:
        parser.error("resolution must be positive and even, and samples must be positive")
    args.out = args.out.resolve()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"capture directory is not empty: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, root = load_bundle(args.bundle or _capture(demo, args))
    if manifest["source"]["demo"] != demo.name:
        parser.error("expected a repot-a-houseplant capture")
    layer = environment(args.out, root, manifest, args.reference_camera)
    traced = args.out / "render"
    render_bundle_usd(
        root, traced, resolution=(TRACED * args.width, TRACED * args.height),
        start=args.start, end=args.end, samples=args.samples, device=args.device,
        python=args.python, environment=layer, studio_lights=False, denoise=True,
        temporal_denoise=False, path_tracing_caches=False, texture_streaming=False,
        write_png=True,
    )
    target = args.out / f"{demo.name}.mp4"
    encode_frames(_film(traced / "rgb", args.out / "frames" if args.png else None), target, manifest["fps"])
    print(target)
    return target


if __name__ == "__main__":
    main("repot-a-houseplant")
