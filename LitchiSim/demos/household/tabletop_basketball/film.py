"""Three independent takes. Camera and cut timing only affect playback."""

import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .look import shoot
from .sound import RATE, clicks


def timing(mode):
    if mode == 0:
        return np.arange(65) / 25
    if mode == 2:
        return np.arange(80) / 25
    return np.interp(
        np.arange(150),
        [0, 20, 26, 32, 45, 52, 83, 101, 124, 135, 149],
        [0.11, 0.91, 1.07, 1.125, 1.178, 1.24, 1.45, 1.585, 1.835, 2.08, 2.64],
    )


def film(takes, folder, python, width=1920, spp=20):
    folder.mkdir(parents=True, exist_ok=False)
    parts = []
    audio = []
    for j, a in enumerate(takes):
        mode = j if len(takes) > 1 else 2
        times = timing(mode)
        path = shoot(a, folder / str(j), python, times, mode, width=width, spp=spp)
        parts.append(Path(path).resolve().relative_to(folder.resolve()).as_posix())
        audio.append(clicks(a, times))
    playlist = folder / "playlist.txt"
    playlist.write_text("".join(f"file '{s}'\n" for s in parts), encoding="utf-8")
    out = folder / "tabletop-basketball.mp4"
    args = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-n",
        "-v",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(playlist),
        "-f",
        "f32le",
        "-ar",
        str(RATE),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        str(out),
    ]
    subprocess.run(
        args, input=np.concatenate(audio).astype("<f4").tobytes(), check=True
    )
    return out
