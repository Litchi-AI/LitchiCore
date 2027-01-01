"""Render the native trajectory with OVRTX.

The default is the playroom film of ``film.py``. ``--original`` keeps the recorded camera and materials of the shared
preview, which is the view to compare with footage of a real toy.
"""

import argparse
import json
from pathlib import Path
import sys

from litchisim.render.ovrtx.rigid_preview import main

NAME = "launch-a-pullback-car"


def capture(config, out):
    """Run the simulation once, writing the solved poses and the measurements into ``out``."""
    from litchisim.core.demo_registry import get_demo
    from litchisim.engine.runner import main as run

    demo = get_demo(NAME)

    def build(cfg):
        setup = demo.load_builder()(cfg)
        verify = setup.verify

        def record_measurements():
            (out / "measurements.json").write_text(json.dumps(verify(), indent=2, allow_nan=False) + "\n")
        setup.verify = record_measurements
        return setup

    run(build, NAME, argv=["--config", str(config or demo.config_path), "--frontend", "ovrtx", "--ovrtx-bundle", str(out / "bundle")])
    return out / "bundle"


def render(argv):
    if "--original" in argv:
        return main(NAME, [option for option in argv if option != "--original"])
    parser = argparse.ArgumentParser(description="Film the pullback car from its native solved poses with OVRTX.")
    parser.add_argument("--original", action="store_true", help="render the recorded camera and materials of the shared preview")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--device", default="cuda:0", help="OVRTX GPU")
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter")
    parser.add_argument("--bundle", type=Path, help="film this recorded bundle instead of running the simulation")
    parser.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="render only these frames; a later run with the same --out and --bundle adds the missing ones")
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.samples) < 1 or args.width % 2 or args.height % 2:
        parser.error("resolution must be positive and even, and samples must be positive")
    out = args.out.resolve()
    if args.bundle is None and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"capture directory is not empty: {out}")

    from . import film

    (out / "film").mkdir(parents=True, exist_ok=True)
    bundle = args.bundle.resolve() if args.bundle else capture(args.config, out)
    manifest = json.loads((bundle / "manifest.json").read_text())
    if args.frames and not 0 <= args.frames[0] <= args.frames[1] < manifest["frames"]:
        parser.error(f"the record has frames 0 to {manifest['frames'] - 1}")
    frames = range(args.frames[0], args.frames[1] + 1) if args.frames else None
    pictures = film.shoot(bundle, out / "film", resolution=(args.width, args.height), samples=args.samples, frames=frames,
                          device=args.device, python=args.python)
    target = out / (NAME + ("-{}-{}".format(*args.frames) if args.frames else "") + ".mp4")
    film.encode(pictures, target, manifest["fps"])
    print(target)
    return target


if __name__ == "__main__":
    render(sys.argv[1:])
