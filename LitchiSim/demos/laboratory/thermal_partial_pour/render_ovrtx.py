"""Film the recorded thermal pour on a teaching-laboratory bench with OVRTX.

    litchisim demo render thermal-partial-pour --out DIR [--record CAPTURE_DIR] [--frames A:B]

Without ``--record`` the scene is first simulated and recorded by ``newton_mpm_pour/cradle_capture.py`` into
``DIR/capture``. The set (``film_set.py``), the water (``film_water.py``) and the shot (``film_shot.py``) only replay
that record. Frames are path traced in short ranges into ``DIR/rgb``; an interrupted run continues after its last
finished range. They are then graded and encoded to ``DIR/thermal-partial-pour.mp4``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter

from litchisim.render.finish import LUMA, encode_frames, encoded, exposure, save_map

from .film_set import build

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/thermal_partial_pour_stirred.yaml"
MEDIA = "thermal-partial-pour.mp4"
SIZE, SAMPLES = (1920, 1080), 32  # samples per pixel for each instant of an exposure
LAUNCH = 240  # instants per renderer launch


def grade(path: Path, index: int) -> np.ndarray:
    """Photographic finish: highlight bloom, a soft contrast curve, lens falloff and fine sensor grain."""
    image = Image.open(path)
    w, h = image.size
    x = np.asarray(image, np.float32) / 255
    bright = Image.fromarray(np.uint8(255 * np.clip((x - 0.80) / 0.20, 0, 1) * x))
    glow = np.asarray(bright.filter(ImageFilter.GaussianBlur(w / 110)), np.float32) / 255
    x = 1 - (1 - x) * (1 - 0.10 * glow)
    x = np.interp(x, (0, 0.10, 0.25, 0.50, 0.78, 0.90, 1), (0, 0.078, 0.220, 0.495, 0.812, 0.920, 0.988)).astype(np.float32)
    luma = x @ LUMA
    x = x * np.array([1.022, 1.0, 0.968], np.float32)  # a little warmer than the neutral render
    saturation = np.interp(np.ptp(x, -1), (0, 0.15, 0.5, 1), (1.22, 1.16, 0.95, 0.88)).astype(np.float32)
    x = luma[..., None] + saturation[..., None] * (x - luma[..., None])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = x * (1 - 0.10 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (w / 2)) ** 2))[..., None]
    rng = np.random.default_rng(9000 + index)
    fine = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), 0.65) * 2.0
    tint = rng.standard_normal((h // 2, w // 2, 3)).astype(np.float32)
    tint = np.dstack([np.asarray(Image.fromarray(tint[..., k]).resize((w, h), Image.Resampling.BICUBIC)) for k in range(3)])
    level = 0.011 * np.sqrt(np.clip(luma, 0.03, 1) * (1.12 - luma))
    x = x + level[..., None] * (fine[..., None] + 0.25 * tint)
    return np.uint8(np.clip(x, 0, 1) * 255 + 0.5)


def launches(capture: Path, frames):
    """Split frames into renderer launches of equal exposure: falling water and the paddle need more instants each."""
    with h5py.File(capture / "states.h5") as h5:
        last = sum(key.isdigit() for key in h5) - 1

        def instants(i):
            near = range(max(i - 3, 0), min(i + 3, last) + 1)
            if any((np.linalg.norm(h5[str(k)]["velocity"][::4], axis=1) > 0.6).sum() > 75 for k in near):
                return 6
            turn = abs(np.dot(h5[str(i)]["stirrer"][3:], h5[str(min(i + 1, last))]["stirrer"][3:]))
            return 3 if turn < 0.9995 else 2

        parts = []
        for index in frames:
            count = instants(index)
            if not parts or parts[-1][1] != count or (len(parts[-1][0]) + 1) * count > LAUNCH:
                parts.append(([], count))
            parts[-1][0].append(index)
    return parts


def trace(capture: Path, environment: Path, work: Path, frames, instants: int, fps: float, rgb: Path) -> None:
    """Path trace recorded frames and write the mean of each one's instants to ``rgb``."""
    from litchisim.render.ovrtx.stage import render_usd

    from .film_shot import export

    shutil.rmtree(work, ignore_errors=True)
    shot = export(capture, work, frames, instants)
    # Streamed textures can drop the dye map to a coarse level on a crowded GPU, which flashes purple.
    render_usd(shot, work / "render", start=0, end=len(frames) * instants - 1, fps=fps, resolution=SIZE, samples=SAMPLES,
               max_bounces=16, denoise=True, path_tracing_caches=False, texture_streaming=False, write_png=True,
               environment=environment, studio_lights=False, background_color=None)
    images = sorted((work / "render/rgb").glob("*.png"))
    for i, index in enumerate(frames):
        save_map(rgb / f"{index:06d}.png", encoded(exposure(images[i * instants:(i + 1) * instants])))
    shutil.rmtree(work)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--record", type=Path, help="an existing capture of the same configuration")
    parser.add_argument("--frames", help="film only recorded frames A:B (end excluded)")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    rgb, environment = out / "rgb", out / "lab.usdc"
    rgb.mkdir(parents=True, exist_ok=True)
    capture = args.record.resolve() if args.record else out / "capture"
    if not args.record and not (capture / "summary.json").is_file():
        from demos.food.newton_mpm_pour.cradle_capture import capture as simulate

        shutil.rmtree(capture, ignore_errors=True)  # left over from an interrupted simulation
        simulate(args.config.resolve(), capture)
    report = json.loads((capture / "summary.json").read_text())
    # Record 0 is the particle fill before its first step, still clear of the glass floor.
    frames = range(1, report["frames"])
    if args.frames:
        first, end = map(int, args.frames.split(":"))
        frames = range(max(first, 1), min(end, report["frames"]))
    build(environment)
    missing = [i for i in frames if not (rgb / f"{i:06d}.png").is_file()]
    for part, instants in launches(capture, missing):
        trace(capture, environment, out / "work", part, instants, report["fps"], rgb)
        print(f"rendered {part[0]}..{part[-1]}", flush=True)
    print(encode_frames((grade(rgb / f"{i:06d}.png", i) for i in frames), out / MEDIA, report["fps"], crf=15))


if __name__ == "__main__":
    main()
