"""From rendered images to a film: texture maps, shutter averaging in linear light, and H.264."""
from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from .video import _ffmpeg_executable

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def save_map(path, values) -> Path:
    """Write a 0..1 image as an 8-bit PNG."""
    Image.fromarray(np.round(np.clip(values, 0, 1) * 255).astype(np.uint8)).save(path)
    return Path(path)


def normal_map(height, pitch=1.0, strength=1.0, *, wrap=False) -> np.ndarray:
    """OpenGL tangent-space normals, 0..1, of a height field with ``pitch`` units per pixel; ``wrap`` for tiles."""
    h = np.pad(height, 1, mode="wrap") if wrap else height
    dy, dx = np.gradient(h, pitch)
    if wrap:
        dy, dx = dy[1:-1, 1:-1], dx[1:-1, 1:-1]
    n = np.dstack([-dx * strength, dy * strength, np.ones_like(dx)])        # image rows run down, v runs up
    return 0.5 + 0.5 * n / np.linalg.norm(n, axis=2, keepdims=True)


def linear(srgb):
    """Display sRGB, 0..1, to linear light."""
    x = np.asarray(srgb, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def encoded(light):
    """Linear light to display sRGB, 0..1."""
    x = np.clip(light, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)


def exposure(images) -> np.ndarray:
    """Mean of the shutter samples of one frame (PNG paths), in linear light."""
    images = list(images)
    return sum(linear(np.asarray(Image.open(p).convert("RGB"), np.float32) / 255) for p in images) / len(images)


def encode_frames(frames, output, fps, *, crf=16, ffmpeg: Path | None = None) -> Path:
    """Encode HxWx3 uint8 arrays, in order, as BT.709 H.264."""
    frames, output = iter(frames), Path(output)
    first = next(frames)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [_ffmpeg_executable(ffmpeg), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{first.shape[1]}x{first.shape[0]}", "-framerate", f"{fps:g}", "-i", "-", "-an",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-movflags", "+faststart", str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for frame in (first, *frames):
            process.stdin.write(frame.tobytes())
    if process.returncode:
        raise RuntimeError(f"ffmpeg could not write {output}")
    return output
