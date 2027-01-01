"""Render solved bar strikes, then add their synchronized free-decay sound."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import numpy as np

from litchisim.render.ovrtx.rigid_preview import main as main
from .sound import ring


def add_audio(video):
    report = json.loads((video.parent / "measurements.json").read_text())
    sample_rate = 44100
    samples = ring(report, sample_rate)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(dir=video.parent) as tmp:
        directory = Path(tmp)
        track = directory / "strikes.wav"
        with wave.open(str(track), "wb") as output:
            output.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            output.writeframes(np.asarray(32767 * samples, dtype="<i2").tobytes())
        result = directory / "with-sound.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video),
                "-i",
                str(track),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                str(result),
            ],
            check=True,
        )
        result.replace(video)


def _capture(args, out):
    """Use the rigid preview runner and keep the solve report for ring()."""
    from litchisim.engine.runner import main as run
    from .scene import build

    def instrument(cfg):
        setup = build(cfg)
        verify = setup.verify

        def measure():
            report = verify()
            (out / "measurements.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

        setup.verify = measure
        return setup

    run(instrument, "play-a-chime-phrase", argv=[
        "--config", str(args.config), "--frontend", "ovrtx", "--ovrtx-bundle", str(out / "bundle"),
        "--set", f"render.camera.width={args.width}", "--set", f"render.camera.height={args.height}",
    ])


def _render(args, out, record):
    import h5py
    from litchisim.render.ovrtx.bundle import load_bundle
    from litchisim.render.ovrtx.stage import render_usd
    from litchisim.render.ovrtx.usd import write_animation_stage
    from .classroom import dress

    manifest, root = load_bundle(record / "bundle")
    if manifest["source"]["demo"] != "play-a-chime-phrase":
        raise ValueError("expected a play-a-chime-phrase capture")
    camera = next(c for c in manifest["cameras"] if c["name"] == manifest["default_camera"])
    fps = float(manifest["fps"])
    with h5py.File(root / manifest["trajectory"], "r") as data:
        poses = data["world_from_object_xyzw"][:]
        views = data["world_from_camera_xyzw"][:, int(camera["index"])]
    frames = np.arange(len(poses)) if args.stills is None else np.asarray(args.stills)
    if frames.min() < 0 or frames.max() >= len(poses):
        raise ValueError("still outside recorded interval")
    render = out / "render"
    render.mkdir()
    source = render / "animation.usdc"
    write_animation_stage(source, root, manifest, poses[frames], views[frames], camera, None)
    room = out / "classroom.usdc"
    dress(room, source, manifest, frames, None if args.source_camera else camera["prim_name"])
    return render_usd(
        source, render, start=0, end=len(frames) - 1, fps=fps, resolution=(args.width, args.height),
        camera_name=camera["prim_name"], device=args.device, python=args.python,
        environment=room, studio_lights=False, samples=args.samples, denoise=True,
        path_tracing_caches=False, texture_streaming=False,
        write_png=args.png or args.stills is not None,
    )


def _cli():
    from .run import DEFAULT_CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--device", default="cuda:0", help="OVRTX GPU")
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter")
    parser.add_argument("--record", type=Path, help="reuse a previous output with bundle/ and measurements.json")
    parser.add_argument("--source-camera", action="store_true", help="keep the recorded evaluation camera")
    parser.add_argument("--png", action="store_true", help="also retain the converged frames in render/rgb/")
    parser.add_argument("--stills", type=int, nargs="+", help="render selected zero-based frames to render/rgb/")
    args = parser.parse_args()
    if min(args.width, args.height, args.samples) < 1 or args.width % 2 or args.height % 2:
        parser.error("resolution must be positive and even, and samples must be positive")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"capture directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    if args.record is None:
        _capture(args, out)
    else:
        shutil.copy2(args.record / "measurements.json", out)
    video = _render(args, out, args.record or out)
    if args.stills is None:
        target = out / "play-a-chime-phrase.mp4"
        shutil.copy2(video, target)
        add_audio(target)
        print(target)


if __name__ == "__main__":
    _cli()
