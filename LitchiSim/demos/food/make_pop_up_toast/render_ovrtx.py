"""Film the original rigid recording at a breakfast counter."""

import argparse
import json
import os
from pathlib import Path
import shutil

from litchisim.core.demo_registry import get_demo
from litchisim.render.ovrtx.rigid_preview import main as main


def _capture(demo, config, out, width, height):
    """Same recording contract as rigid_preview, including the task's final checks."""
    from litchisim.engine.runner import main as run

    def build(cfg):
        setup = demo.load_builder()(cfg)
        verify = setup.verify

        def record_measurements():
            report = verify()
            (out / "measurements.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

        setup.verify = record_measurements
        return setup

    bundle = out / "bundle"
    run(build, demo.name, argv=["--config", str(config), "--frontend", "ovrtx",
                                "--ovrtx-bundle", str(bundle), "--set", f"render.camera.width={width}",
                                "--set", f"render.camera.height={height}"])
    return bundle


def _relative_assets(path):
    """Relocate the references issued by the shared USD exporters without editing their inputs."""
    from pxr import Sdf, UsdUtils

    layer = Sdf.Layer.FindOrOpen(str(path))
    UsdUtils.ModifyAssetPaths(
        layer, lambda p: Path(os.path.relpath(p, path.parent)).as_posix() if os.path.isabs(p) else p
    )
    layer.Save()


def _film(bundle, out, args):
    import h5py
    import numpy as np

    from litchisim.render.ovrtx.bundle import load_bundle
    from litchisim.render.ovrtx.stage import render_usd
    from litchisim.render.ovrtx.usd import write_animation_stage
    from .breakfast import dress

    manifest, root = load_bundle(bundle)
    if manifest["source"]["demo"] != "make-pop-up-toast":
        raise ValueError("expected a make-pop-up-toast recording")
    camera = next(c for c in manifest["cameras"] if c["name"] == manifest["default_camera"])
    indices = np.arange(manifest["frames"]) if args.frames is None else np.asarray(args.frames)
    if indices.min() < 0 or indices.max() >= manifest["frames"] or np.any(np.diff(indices) <= 0):
        raise ValueError("choose increasing frame indices within the recording")
    with h5py.File(root / manifest["trajectory"], "r") as data:
        poses = data["world_from_object_xyzw"][:][indices]
        cameras = data["world_from_camera_xyzw"][:, camera["index"]][indices]
        times = data["time_s"][:][indices]

    source = out / "animation.usdc"
    write_animation_stage(source, root, manifest, poses, cameras, camera, None)
    _relative_assets(source)
    environment = out / "breakfast.usdc"
    dress(source, environment, manifest, times, None if args.recorded_camera else camera["prim_name"])
    video = render_usd(
        source, out / "render", start=0, end=len(times) - 1, fps=manifest["fps"],
        resolution=(args.width, args.height), samples=args.samples, denoise=True,
        camera_name=camera["prim_name"], device=args.device, python=args.python,
        environment=environment, studio_lights=False, path_tracing_caches=False,
        texture_streaming=False, write_png=args.png,
    )
    _relative_assets(out / "render" / "render.usda")
    return video


def _cli(argv=None):
    demo = get_demo("make-pop-up-toast")
    parser = argparse.ArgumentParser(description="Render make-pop-up-toast from native solved poses with OVRTX.")
    parser.add_argument("--config", type=Path, default=demo.config_path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--device", default="cuda:0", help="OVRTX GPU")
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter")
    parser.add_argument("--bundle", type=Path, help="reuse an existing recording without running the solver")
    parser.add_argument("--recorded-camera", action="store_true", help="use the original evaluation view")
    parser.add_argument("--frames", type=int, nargs="+", help="preview selected zero-based source frames")
    parser.add_argument("--png", action="store_true", help="keep lossless frames alongside the film")
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.samples) < 1 or args.width % 2 or args.height % 2:
        parser.error("resolution must be positive and even, and samples must be positive")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"capture directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    bundle = args.bundle or _capture(demo, args.config, out, args.width, args.height)
    video = _film(bundle, out, args)
    target = out / "make-pop-up-toast.mp4"
    shutil.copy2(video, target)
    print(target)
    return target


if __name__ == "__main__":
    _cli()
