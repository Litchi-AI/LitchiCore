"""Encode offline-render PNG sequences without a repository shell script."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TextIO

import numpy as np


_FRAME_NAMES = (
    (re.compile(r"frame_(\d+)\.png"), "frame_"),
    (re.compile(r"(\d+)\.png"), ""),
)


def _cache_fps(path: Path) -> float:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
    return float(meta["fps"])


def resolve_fps(*, explicit: float | None, cache: Path | None) -> float:
    """Resolve an explicit FPS or read it from Recorder cache metadata."""

    fps = explicit
    if fps is None and cache is not None:
        fps = _cache_fps(cache.expanduser().resolve())
    if fps is None:
        fps = 60.0
    if fps <= 0.0:
        raise ValueError("frame rate must be positive")
    return float(fps)


def _ffmpeg_executable(configured: Path | None) -> str:
    if configured is not None:
        resolved = configured.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"ffmpeg does not exist: {resolved}")
        return str(resolved)
    system = shutil.which("ffmpeg")
    if system is not None:
        return system
    try:
        import imageio_ffmpeg
    except ModuleNotFoundError as exc:
        raise FileNotFoundError(
            "ffmpeg was not found on PATH and imageio-ffmpeg is unavailable"
        ) from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def _frame_sequence(frames_dir: Path) -> tuple[str, int, int]:
    matches: list[tuple[str, str]] = []
    for pattern, prefix in _FRAME_NAMES:
        current = [
            (match.group(1), prefix)
            for path in frames_dir.glob(f"{prefix}*.png")
            if (match := pattern.fullmatch(path.name)) is not None
        ]
        if current:
            matches.extend(current)
            break
    if not matches:
        raise FileNotFoundError(
            f"no frame_0000.png or 000000.png sequence under {frames_dir}"
        )
    widths = {len(digits) for digits, _ in matches}
    if len(widths) != 1:
        raise ValueError("frame sequence must use uniform zero padding")
    width = widths.pop()
    prefix = matches[0][1]
    indices = sorted(int(digits) for digits, _ in matches)
    expected = list(range(indices[0], indices[-1] + 1))
    if indices != expected:
        missing = sorted(set(expected) - set(indices))
        raise ValueError(f"frame sequence has gaps: missing {missing[:10]}")
    return f"{prefix}%0{width}d.png", indices[0], len(indices)


def _frame_range(frames_dir: Path) -> tuple[int, int]:
    """Return the first index and length of a supported PNG sequence."""

    _, start, count = _frame_sequence(frames_dir)
    return start, count


def encode_png_sequence(
    frames_dir: Path,
    output: Path,
    *,
    fps: float,
    crf: int = 18,
    bt709: bool = False,
    ffmpeg: Path | None = None,
    stdout: TextIO | None = None,
) -> Path:
    """Encode PNGs as H.264; optionally convert/tag photographic output as BT.709."""

    stdout = stdout or sys.stdout
    if not 0 <= crf <= 51:
        raise ValueError("H.264 CRF must be between 0 and 51")
    frames_dir = frames_dir.expanduser().resolve()
    output = output.expanduser().resolve()
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"frame directory does not exist: {frames_dir}")
    input_pattern, start_number, frame_count = _frame_sequence(frames_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        _ffmpeg_executable(ffmpeg),
        "-y",
        "-framerate",
        f"{fps:g}",
        "-start_number",
        str(start_number),
        "-i",
        str(frames_dir / input_pattern),
        "-frames:v",
        str(frame_count),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        "medium",
    ]
    if bt709:
        command += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                    "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-colorspace", "bt709"]
    command += ["-movflags", "+faststart", str(output)]
    print(
        f"encoding {frame_count} frames from {frames_dir} to {output} @ {fps:g} fps",
        file=stdout,
    )
    subprocess.run(command, check=True)
    print(f"wrote {output}", file=stdout)
    return output
