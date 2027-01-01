"""Capture the native solved poses once and film them in the laundry room with OVRTX."""

import argparse
import json
from pathlib import Path
import shutil

from litchisim.core.demo_registry import get_demo

NAME = "roll-lint-off-a-sleeve"


def capture(demo, config, bundle, measurements, width, height):
    """Run the demo and record its poses and measurements."""
    from litchisim.engine.runner import main as run

    def build(cfg):
        setup = demo.load_builder()(cfg)
        verify = setup.verify

        def record_measurements():
            measurements.write_text(json.dumps(verify(), indent=2, allow_nan=False) + "\n")

        setup.verify = record_measurements
        return setup

    run(build, NAME, argv=["--config", str(config), "--frontend", "ovrtx", "--ovrtx-bundle", str(bundle),
                           "--set", f"render.camera.width={width}", "--set", f"render.camera.height={height}"])


def film(bundle, out, *, view="film", **options):
    """Render a captured bundle with the laundry layer; ``view="config"`` keeps the recorded camera."""
    from litchisim.render.ovrtx.bundle import load_bundle
    from litchisim.render.ovrtx.stage import render_bundle_usd

    from .laundry import write_layer

    manifest, root = load_bundle(bundle)
    camera = manifest["cameras"][0]["prim_name"] if view == "film" else None
    layer, _ = write_layer(out / "look", root, manifest, camera=camera)
    return render_bundle_usd(bundle, out / "render", environment=layer, studio_lights=False, background_color=None,
                             denoise=True, path_tracing_caches=False, texture_streaming=False, max_bounces=8, **options)


def main(argv=None):
    demo = get_demo(NAME)
    parser = argparse.ArgumentParser(description=f"Render {NAME} from native solved poses with OVRTX.")
    parser.add_argument("--config", type=Path, default=demo.config_path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="film this captured bundle instead of running the solver")
    parser.add_argument("--view", choices=("film", "config"), default="film", help="film camera or the config camera")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--device", default="cuda:0", help="OVRTX GPU")
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter")
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.samples) < 1 or args.width % 2 or args.height % 2:
        parser.error("resolution must be positive and even, and samples must be positive")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"capture directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    bundle = args.replay
    if bundle is None:
        bundle = out / "bundle"
        capture(demo, args.config, bundle, out / "measurements.json", args.width, args.height)
    video = film(bundle, out, view=args.view, resolution=(args.width, args.height), samples=args.samples,
                 device=args.device, python=args.python)
    target = out / f"{NAME}.mp4"
    shutil.copy2(video, target)
    print(target)
    return target


if __name__ == "__main__":
    main()
