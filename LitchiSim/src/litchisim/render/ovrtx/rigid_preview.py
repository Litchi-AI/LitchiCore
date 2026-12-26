"""Capture a rigid demo with the shared runner and render its measured poses."""
import argparse
import json
from pathlib import Path
import shutil

from litchisim.core.demo_registry import get_demo


def main(name, argv=None):
    demo = get_demo(name)
    parser = argparse.ArgumentParser(description=f"Render {name} from native solved poses with OVRTX.")
    parser.add_argument("--config", type=Path, default=demo.config_path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--device", default="cuda:0", help="OVRTX GPU")
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter")
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.samples) < 1 or args.width % 2 or args.height % 2:
        parser.error("resolution must be positive and even, and samples must be positive")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"capture directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    from litchisim.engine.runner import main as run
    from litchisim.render.ovrtx.stage import render_bundle_usd

    def build(cfg):
        setup = demo.load_builder()(cfg)
        verify = setup.verify

        def record_measurements():
            report = verify()
            (out / "measurements.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        setup.verify = record_measurements
        return setup

    bundle = out / "bundle"
    run(build, name, argv=["--config", str(args.config), "--frontend", "ovrtx",
                           "--ovrtx-bundle", str(bundle), "--set", f"render.camera.width={args.width}",
                           "--set", f"render.camera.height={args.height}"])
    video = render_bundle_usd(bundle, out / "render", samples=args.samples, denoise=True,
                              path_tracing_caches=False, device=args.device, python=args.python)
    target = out / f"{name}.mp4"
    shutil.copy2(video, target)
    print(target)
    return target
