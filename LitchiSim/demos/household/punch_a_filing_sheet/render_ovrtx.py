"""Render the native solved trajectory at an office filing desk."""

import argparse
import json
import os
from pathlib import Path
import shutil

from litchisim.core.demo_registry import get_demo
from litchisim.render.ovrtx.rigid_preview import main as main

_NAME = "punch-a-filing-sheet"


def _capture(demo, config, out):
    from litchisim.engine.runner import main as run

    def build(cfg):
        setup = demo.load_builder()(cfg)
        verify = setup.verify

        def measurements():
            report = verify()
            (out / "measurements.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            return report

        setup.verify = measurements
        return setup

    bundle = out / "bundle"
    run(build, _NAME, argv=["--config", str(config), "--frontend", "ovrtx", "--ovrtx-bundle", str(bundle)])
    return bundle


def _relative(path, layer):
    return Path(os.path.relpath(path, layer.parent)).as_posix()


def _replay(bundle, out, args):
    import h5py
    import numpy as np
    from pxr import Sdf, Usd

    from litchisim.render.ovrtx.bundle import load_bundle
    from litchisim.render.ovrtx.stage import render_usd
    from litchisim.render.ovrtx.usd import write_animation_stage
    from .office import dress

    manifest, root = load_bundle(bundle)
    if manifest["source"]["demo"] != _NAME:
        raise ValueError(f"Expected a {_NAME} recording")
    camera = next(c for c in manifest["cameras"] if c["name"] == manifest["default_camera"])
    indices = np.arange(manifest["frames"]) if args.frames is None else np.asarray(args.frames)
    if np.any(indices < 0) or np.any(indices >= manifest["frames"]):
        raise ValueError("Preview frame outside the captured range")
    with h5py.File(root / manifest["trajectory"]) as data:
        poses = data["world_from_object_xyzw"][:][indices]
        views = data["world_from_camera_xyzw"][:, camera["index"]][indices]
    source = out / "animation.usdc"
    write_animation_stage(source, root, manifest, poses, views, camera, None)
    stage = Usd.Stage.Open(str(source))
    for item in manifest["objects"]:
        prim = stage.GetPrimAtPath("/World/" + item["prim_name"])
        prim.GetReferences().SetReferences([Sdf.Reference(_relative(root / item["asset"], source))])
    environment = out / "office.usdc"
    dress(stage, manifest["objects"], environment, indices)
    stage.GetRootLayer().Save()
    video = render_usd(
        source, out / "render", start=0, end=len(indices) - 1, fps=manifest["fps"],
        resolution=(args.width, args.height), samples=args.samples, denoise=True,
        device=args.device, python=args.python, studio_lights=False, environment=environment,
        camera_name=camera["prim_name"] if args.recorded_camera else "ReleaseCamera",
        path_tracing_caches=False, texture_streaming=False, write_png=args.png,
    )
    # Keep the worker's composition usable after moving the capture and film together.
    path = video.parent / "render.usda"
    layer = Sdf.Layer.FindOrOpen(str(path))
    layer.subLayerPaths = [_relative(p, path) for p in layer.subLayerPaths]
    layer.Save()
    return video


def _cli():
    demo = get_demo(_NAME)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=demo.config_path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--device", default="cuda:0", help="OVRTX GPU")
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter")
    parser.add_argument("--bundle", type=Path, help="Replay a previously captured punch bundle")
    parser.add_argument("--frames", type=int, nargs="+", help="Preview selected zero-based recorded frames")
    parser.add_argument("--recorded-camera", action="store_true", help="Use the evaluation camera and cuts")
    parser.add_argument("--png", action="store_true", help="Keep lossless frames in render/rgb")
    args = parser.parse_args()
    if min(args.width, args.height, args.samples) < 1 or args.width % 2 or args.height % 2:
        parser.error("resolution must be positive and even, and samples must be positive")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"capture directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    bundle = args.bundle or _capture(demo, args.config, out)
    video = _replay(bundle, out, args)
    print(shutil.copy2(video, out / f"{_NAME}.mp4"))


if __name__ == "__main__":
    _cli()
