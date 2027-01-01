"""Light and photograph a native hand-truck take using the shared OVRTX worker."""
import argparse
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
from pxr import Usd

from litchisim.core.demo_registry import get_demo
from litchisim.render.ovrtx.bundle import load_bundle
from litchisim.render.ovrtx.film import film_camera
# Preserve the original library entry point for callers rendering a rigid demo.
from litchisim.render.ovrtx.rigid_preview import main as main
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.usd import write_animation_stage

from .aisle import dress

NAME = "move-boxes-by-hand-truck"


def capture(demo, args, out):
    """Keep the rigid preview's native runner, verification and bundle contract."""
    from litchisim.engine.runner import main as run

    def build(cfg):
        setup = demo.load_builder()(cfg)
        verify = setup.verify

        def report():
            result = verify()
            (out / "measurements.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        setup.verify = report
        return setup

    bundle = out / "bundle"
    run(build, NAME, argv=["--config", str(args.config), "--frontend", "ovrtx",
                           "--ovrtx-bundle", str(bundle), "--set", f"render.camera.width={args.width}",
                           "--set", f"render.camera.height={args.height}"])
    return bundle


def photograph(stage, poses, times):
    """Block the cuts on the default action. Track the measured truck, never the light rig."""
    views = []
    for i, t in enumerate(times):
        axle = poses["near_tire"][i, 0]
        if t < 2.64:
            target = (-.111, 0, .327)
            offset, lens, stop = (1.85, -1.69, .83), 41, 2.6
        elif t < 5.52:
            target = (-.19, 0, .219)
            offset, lens, stop = (.955, -1.18, .405), 45, 4.5
        elif t < 12.84:
            target = (-.025, 0, .32)
            offset, lens, stop = (1.38, -1.56, .615), 38, 2.8
        elif t < 16:
            target = (-.57, 0, .773)
            offset, lens, stop = (1.055, -.195, .081), 52, 4.0
        elif 19.0 <= t < 21.8:
            target = (axle + .083, -.116, .226)
            offset, lens, stop = (.86, -1.42, .256), 52, 4.0
        elif t < 24.8:
            target = (axle + .035, 0, .425)
            offset, lens, stop = (1.54, -1.90, .57), 40, 2.35
        elif t < 31.6:
            target = (.07, 0, .424)
            offset, lens, stop = (1.62, -1.47, .71), 39, 3.4
        elif t < 36:
            target = (.47, 0, .33)
            offset, lens, stop = (1.69, -1.64, .96), 40, 3.
        elif t < 41.4:
            target = (.235, 0, .234)
            offset, lens, stop = (1.103, -1.227, .57), 48, 4.
        else:
            target = (.38, 0, .33)
            offset, lens, stop = (2.34, -1.16, 1.10), 40, 2.85
        views.append((np.add(target, offset), target, target, lens, stop))
    film_camera(stage, "/World/ReleaseCamera", *zip(*views))


def prepare(out, bundle, args):
    manifest, root = load_bundle(bundle)
    if manifest["source"]["demo"] != NAME:
        raise ValueError(f"expected a {NAME} bundle")
    camera = next(c for c in manifest["cameras"] if c["name"] == manifest["default_camera"])
    fps = float(manifest["fps"])
    with h5py.File(root / manifest["trajectory"]) as data:
        frames = np.arange(len(data["time_s"]))
        if args.frames:
            frames = np.array([int(i) for i in args.frames.split(",")])
            if frames.min() < 0 or frames.max() >= len(data["time_s"]):
                raise ValueError("still outside the recording")
        objects = data["world_from_object_xyzw"][:][frames]
        recorded = data["world_from_camera_xyzw"][:, camera["index"]]
        times = data["time_s"][:][frames]

    source = out / "animation.usdc"
    write_animation_stage(source, root, manifest, objects, recorded[frames], camera, None)
    stage = Usd.Stage.Open(str(source))
    use_original = args.recorded_camera or np.all(recorded == recorded[0])
    if not use_original:
        photograph(stage, {item["name"]: objects[:, item["index"]] for item in manifest["objects"]}, times)
        stage.GetRootLayer().Save()
    dress(out, stage, root, manifest)
    info = dict(camera=camera["prim_name"] if use_original else "ReleaseCamera", fps=fps, count=len(frames))
    (out / "take.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def _cli(argv=None):
    demo = get_demo(NAME)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=demo.config_path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--python", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--bundle", type=Path, help="Replay a solved native bundle")
    source.add_argument("--prepared", type=Path, help="Reuse animation, cameras and set from a previous output")
    parser.add_argument("--recorded-camera", action="store_true", help="Keep the evaluation camera")
    parser.add_argument("--frames", help="Comma-separated native indices for a still review")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, help="Last frame, inclusive")
    parser.add_argument("--png", action="store_true", help="Keep lossless frames as well as video")
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.samples) < 1 or args.width % 2 or args.height % 2:
        parser.error("resolution must be positive and even and samples must be positive")
    if args.prepared and (args.frames or args.recorded_camera):
        parser.error("a prepared stage already has its frame list and camera")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"capture directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    if args.prepared:
        cache = args.prepared.resolve()
        info = json.loads((cache / "take.json").read_text())
    else:
        cache = out
        info = prepare(out, args.bundle or capture(demo, args, out), args)
    video = render_usd(
        cache / "animation.usdc", out / "render", environment=cache / "aisle.usdc",
        start=args.start, end=args.end if args.end is not None else info["count"] - 1,
        camera_name=info["camera"], resolution=(args.width, args.height), fps=info["fps"],
        samples=args.samples, denoise=True, path_tracing_caches=False, texture_streaming=False,
        studio_lights=False, device=args.device, python=args.python, write_png=args.png or bool(args.frames),
    )
    target = out / f"{NAME}.mp4"
    shutil.copy2(video, target)
    print(target)
    return target


if __name__ == "__main__":
    _cli()
