"""Render the warehouse film from the standard rigid-body recording."""
import argparse
import json
from pathlib import Path
import shutil

from litchisim.core.demo_registry import get_demo
from litchisim.render.ovrtx.rigid_preview import main as main

NAME = "tote-braking"


def capture(demo, args, out):
    """Keep the runner's verification and its unmodified evaluation camera."""
    from litchisim.engine.runner import main as run

    def build(cfg):
        setup = demo.load_builder()(cfg)
        verify = setup.verify

        def measure():
            values = verify()
            (out / "measurements.json").write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")

        setup.verify = measure
        return setup

    bundle = out / "bundle"
    run(build, NAME, argv=[
        "--config", str(args.config), "--frontend", "ovrtx", "--ovrtx-bundle", str(bundle),
        "--set", f"render.camera.width={args.width}", "--set", f"render.camera.height={args.height}",
    ])
    return bundle


def prepare(bundle, out, *, original_camera=False, frames=slice(None)):
    """Keep native animation and photographic overrides in separate layers."""
    import h5py
    from litchisim.render.ovrtx.bundle import load_bundle
    from litchisim.render.ovrtx.usd import write_animation_stage
    from .warehouse import dress

    manifest, root = load_bundle(bundle)
    camera = next(c for c in manifest["cameras"] if c["name"] == manifest["default_camera"])
    with h5py.File(root / manifest["trajectory"]) as data:
        poses = data["world_from_object_xyzw"][:][frames]
        observer = data["world_from_camera_xyzw"][:, camera["index"]][frames]
        times = data["time_s"][:][frames]
    source = out / "render" / "animation.usdc"
    source.parent.mkdir()
    write_animation_stage(source, root, manifest, poses, observer, camera, None)
    settings = dict(source=source, fps=manifest["fps"], camera_name=camera["prim_name"])
    if any(obj["name"] == "trigger" for obj in manifest["objects"]):
        environment = out / "warehouse.usdc"
        dress(source, environment, manifest, camera, times, original_camera)
        settings.update(environment=environment, studio_lights=False, texture_streaming=False)
    return settings, len(times)


def render(settings, out, start, end, resolution, samples, **options):
    from litchisim.render.ovrtx.stage import render_usd

    return render_usd(**settings, output=out, start=start, end=end, resolution=resolution,
                      samples=samples, denoise=True, path_tracing_caches=False, **options)


def _cli(argv=None):
    demo = get_demo(NAME)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=demo.config_path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--device", default="cuda:0", help="OVRTX GPU")
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter")
    parser.add_argument("--bundle", type=Path, help="replay a previous native tote recording")
    parser.add_argument("--original-camera", action="store_true", help="use the recorded evaluation view")
    parser.add_argument("--png", action="store_true", help="keep lossless frames in render/rgb")
    args = parser.parse_args(argv)
    if min(args.width, args.height, args.samples) < 1 or args.width % 2 or args.height % 2:
        parser.error("resolution must be positive and even, and samples must be positive")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"capture directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    bundle = args.bundle or capture(demo, args, out)
    settings, count = prepare(bundle, out, original_camera=args.original_camera)
    video = render(settings, out / "render", 0, count - 1, (args.width, args.height),
                   args.samples, device=args.device, python=args.python, write_png=args.png)
    target = out / f"{NAME}.mp4"
    shutil.copy2(video, target)
    print(target)
    return target


if __name__ == "__main__":
    _cli()
