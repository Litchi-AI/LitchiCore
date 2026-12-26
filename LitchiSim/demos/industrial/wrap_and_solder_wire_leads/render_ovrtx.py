"""Render the wrap-and-solder-wire-leads film with OVRTX.

    python -m demos.industrial.wrap_and_solder_wire_leads.render_ovrtx --out DIR --record RUN_DIR [--frames START:END]
    python -m demos.industrial.wrap_and_solder_wire_leads.render_ovrtx --out DIR --offline-reference

The stage replays the record (``replay.py``) inside a repair shop that is set dressing only (``set_dressing.py``).
Shots, lights and the grade are ``render.look`` of the config. Frames already in ``DIR/frames`` are kept, so ranges can
be rendered by separate runs with the same ``--out``. The film, the short ``cell.mp4`` and ``poster.jpg`` are each
written once their frames are there; what reaches beyond a short record is left out. ``--offline-reference`` first
records the film with CPU dynamics and a CUDA solder pool.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np
import yaml

from litchisim.render.ovrtx.film import new_stage
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.video import _ffmpeg_executable

from .replay import write_stage
from .set_dressing import add_lights, add_shop
from .surfaces import Palette
from .visual_robot import RobotVisuals

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/wrap_and_solder_wire_leads.yaml"
MEDIA = "wrap-and-solder-wire-leads.mp4"
HDRI = ROOT / "data/runtime/glue_two_boards/hdri/carpentry_shop_01_2k.hdr"     # CC0, see its SOURCES.md


def record_offline_reference(config: Path, out: Path) -> None:
    """Use the shared headless runner to generate the requested offline reference."""
    from litchisim.engine.runner import main as run
    from .scene import build

    run(build, demo_name="wrap_and_solder_wire_leads",
        argv=["--config", str(config), "--headless", "--set", "sim.offline_reference=true",
              "--set", f"output.dir={out}"])


def write_environment(path: Path, look: dict, maps: Path) -> None:
    """The render-only layer with the set and all lights."""
    stage = new_stage(path)
    add_shop(stage, Palette(stage, maps))
    add_lights(stage, look, HDRI)
    stage.GetRootLayer().Save()


def encode(images: list[Path], grade: str, output: Path, fps: float, ffmpeg: str) -> None:
    """Grade consecutive images into a film, or one image into a still."""
    still = len(images) == 1
    codec = ["-q:v", "2"] if still else ["-c:v", "libx264", "-crf", "16", "-preset", "slow", "-movflags", "+faststart"]
    command = [ffmpeg, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", f"{fps:g}", "-c:v", "png", "-i", "-",
               "-vf", grade if still else f"{grade},format=yuv420p", *codec, str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for image in images:
            process.stdin.write(image.read_bytes())
    if process.returncode:
        raise RuntimeError(f"ffmpeg could not write {output}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--config", type=Path, default=CONFIG)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--record", type=Path, help="replay a run directory or its record.npz")
    source.add_argument("--offline-reference", action="store_true",
                        help="generate a recording with CPU dynamics and a CUDA solder pool")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, help="path-tracing samples per pixel (default render.look.samples)")
    parser.add_argument("--frames", help="START:END (inclusive) record frames to render")
    parser.add_argument("--chunk-frames", type=int, default=60, help="frames per stage, which bounds its memory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--python", type=Path)
    parser.add_argument("--ffmpeg", type=Path)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    look, out = cfg["render"]["look"], args.out.expanduser().resolve()
    record = args.record or out / "sim"
    if args.offline_reference and not (record / "record.npz").exists():
        record_offline_reference(args.config, record)
    rec = dict(np.load(record if record.is_file() else record / "record.npz"))
    if "joint_liquid" not in rec:
        raise SystemExit(f"{record} was made before the demo recorded joint_liquid, which the solder's finish needs: "
                         "record the film again")
    total, fps = len(rec["t"]), float(rec["fps"])
    first, last = map(int, args.frames.split(":")) if args.frames else (0, total - 1)
    last = min(last, total - 1)
    images = [out / f"frames/{f:06d}.png" for f in range(total)]
    images[0].parent.mkdir(parents=True, exist_ok=True)

    work = out / f"work_{first:04d}_{last:04d}"
    work.mkdir(exist_ok=True)
    write_environment(work / "environment.usdc", look, work / "maps")
    robot = RobotVisuals(cfg)
    wanted = [f for f in range(first, last + 1) if not images[f].exists()]
    for start in range(0, len(wanted), args.chunk_frames):
        frames = wanted[start:start + args.chunk_frames]
        stage, rendered = work / f"stage_{frames[0]:04d}.usdc", work / f"render_{frames[0]:04d}"
        write_stage(stage, cfg, rec, robot, frames, work / "maps")
        shutil.rmtree(rendered, ignore_errors=True)                         # what a failed run left
        render_usd(stage, rendered, start=0, end=len(frames) - 1, fps=fps, samples=args.samples or look["samples"],
                   resolution=(args.width, 2 * round(args.width * 9 / 32)), denoise=True, path_tracing_caches=False,
                   texture_streaming=False, camera_name="MainCamera", environment=work / "environment.usdc",
                   studio_lights=False, background_color=None, write_png=True, device=args.device, python=args.python,
                   ffmpeg=args.ffmpeg)
        for f, image in zip(frames, sorted((rendered / "rgb").glob("*.png")), strict=True):
            shutil.move(image, images[f])
        stage.unlink()

    short = [f for a, b in look["cell"] for f in range(a, b)]
    for cut, name in ((range(total), MEDIA), (short, "cell.mp4"), ([look["poster"]], "poster.jpg")):
        if cut and max(cut) < total and all(images[f].exists() for f in cut):
            encode([images[f] for f in cut], look["grade"], out / name, fps, _ffmpeg_executable(args.ffmpeg))
            print(out / name)


if __name__ == "__main__":
    main()
