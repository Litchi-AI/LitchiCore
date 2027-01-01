"""Capture the chalk wipe and light its recorded textures in a classroom."""

import argparse
import subprocess
from pathlib import Path

from .._board_wipe.render_ovrtx import main
from .scene import build

CONFIG = Path(__file__).resolve().parents[3] / "configs/board_wipe.yaml"


def _join(folder, clips, fps):
    """Copy the native H.264 streams with exact source-frame durations."""
    from litchisim.render.video import _ffmpeg_executable

    playlist = folder / "segments.ffconcat"
    playlist.write_text("ffconcat version 1.0\n" + "".join(
        f"file {path.relative_to(folder).as_posix()}\nduration {length / fps:.9f}\n"
        for path, length in clips
    ))
    video = folder / "demo.mp4"
    subprocess.run([_ffmpeg_executable(None), "-loglevel", "error", "-n", "-f", "concat",
                    "-i", str(playlist), "-c", "copy", "-movflags", "+faststart", str(video)], check=True)
    return video


def _cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--python", type=Path, help="Separate OVRTX worker interpreter")
    parser.add_argument("--bundle", type=Path, help="Replay an existing board-wipe capture")
    parser.add_argument("--source-view", action="store_true", help="Keep the configured comparison camera")
    parser.add_argument("--range", type=int, nargs=2, action="append", metavar=("FIRST", "LAST"),
                        help="Inclusive source frames, repeatable for stills and segments")
    parser.add_argument("--stills", type=int, nargs="+", help="Preview specific captured frames together")
    parser.add_argument("--png", action="store_true", help="Also keep lossless source frames")
    args = parser.parse_args()
    resolution = None
    if args.width is not None or args.height is not None:
        if not args.width or not args.height or min(args.width, args.height) < 2 or args.width % 2 or args.height % 2:
            parser.error("--width and --height must both be positive even integers")
        resolution = (args.width, args.height)
    if args.samples < 1:
        parser.error("--samples must be positive")
    output = args.out.expanduser().resolve()
    if args.bundle:
        if args.capture_only or args.duration is not None:
            parser.error("--duration and --capture-only apply only to a new capture")
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"refusing to overwrite demo output: {output}")
    else:
        argv = ["--config", str(args.config), "--out", str(output), "--capture-only"]
        if args.duration is not None:
            argv.extend(["--duration", str(args.duration)])
        main(build, CONFIG, argv)
        if args.capture_only:
            return

    import h5py

    from litchisim.render.ovrtx import load_bundle
    from litchisim.render.ovrtx.stage import render_usd
    from litchisim.render.ovrtx.usd import write_animation_stage

    from .classroom import classroom

    manifest, bundle = load_bundle(args.bundle or output / "bundle")
    frames = manifest["frames"]
    if args.stills:
        if args.range or min(args.stills) < 0 or max(args.stills) >= frames or args.stills != sorted(args.stills):
            parser.error("--stills requires ordered source indices and no --range")
        frames = len(args.stills)
    ranges = args.range or [(0, frames - 1)]
    if any(not 0 <= start <= end < frames for start, end in ranges):
        parser.error("frame range outside the recorded wipe")

    room, cuts = classroom(output / "classroom", manifest, bundle, args.source_view, args.stills)
    # Share a single native animation stage across all shots. For a still sheet
    # select the same recorded rows for poses, camera and both changing maps.
    source = output / "animation.usdc"
    camera = manifest["cameras"][0]
    rows = args.stills or slice(None)
    with h5py.File(bundle / manifest["trajectory"], "r") as data:
        write_animation_stage(source, bundle, manifest, data["world_from_object_xyzw"][:][rows],
                              data["world_from_camera_xyzw"][:][rows, camera["index"]], camera,
                              data["texture_index"][:][rows])

    for start, end in ranges:
        folder = output / "render"
        if args.range:
            folder /= f"{start:06d}-{end:06d}"
        # Above 32 spp OVRTX accumulates across submissions. A camera cut
        # can restart accumulation indefinitely, so warm up each view separately.
        switches = [t for t in cuts if start < t <= end] if args.samples > 32 else []
        clips = []
        for first, stop in zip([start, *switches], [*switches, end + 1], strict=True):
            shot_dir = folder / f"shot_{first:06d}" if switches else folder
            video = render_usd(
                source, shot_dir, start=first, end=stop - 1, fps=manifest["fps"],
                camera_name=camera["prim_name"], resolution=resolution or (camera["width"], camera["height"]),
                samples=args.samples, environment=room, studio_lights=False, path_tracing_caches=False,
                texture_streaming=False, denoise=True, device=args.device, python=args.python,
                write_png=args.png or bool(args.stills),
            )
            clips.append((video, stop - first))
        print(_join(folder, clips, manifest["fps"]) if switches else clips[0][0])


if __name__ == "__main__":
    _cli()
