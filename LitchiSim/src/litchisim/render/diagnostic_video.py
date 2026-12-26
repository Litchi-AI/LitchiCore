"""Shared layouts for demo diagnostic RGB/tactile videos."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _as_bgr(image: np.ndarray) -> np.ndarray:
    import cv2

    image = np.asarray(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"unsupported image shape: {image.shape}")


def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    import cv2

    image = _as_bgr(image)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (
            max(1, int(round(image.shape[1] * scale))),
            max(1, int(round(image.shape[0] * scale))),
        ),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST,
    )
    canvas = np.full((height, width, 3), 20, dtype=np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def label(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.7,
    color: tuple[int, int, int] = (235, 235, 235),
    thickness: int = 2,
) -> None:
    import cv2

    cv2.putText(
        canvas,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def panel(image: np.ndarray, title: str, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 14, dtype=np.uint8)
    label(canvas, title, (12, 29), scale=0.7)
    canvas[38:] = _fit(image, width, height - 38)
    return canvas


def tactile_mosaic(
    images: Sequence[np.ndarray],
    title: str,
    width: int,
    height: int,
) -> np.ndarray:
    if len(images) != len(FINGERS):
        raise ValueError("expected five tactile images")
    canvas = np.full((height, width, 3), 14, dtype=np.uint8)
    label(canvas, title, (12, 29), scale=0.66)
    columns = 5 if width / max(height, 1) > 2.2 else 2
    rows = math.ceil(len(FINGERS) / columns)
    gap = 8
    top = 42
    tile_width = (width - gap * (columns + 1)) // columns
    tile_height = (height - top - gap * (rows + 1)) // rows
    for index, (finger, image) in enumerate(zip(FINGERS, images, strict=True)):
        row, column = divmod(index, columns)
        x = gap + column * (tile_width + gap)
        y = top + gap + row * (tile_height + gap)
        canvas[y : y + tile_height, x : x + tile_width] = _fit(
            image, tile_width, tile_height
        )
        label(
            canvas,
            f"{finger} [{int(np.min(image))},{int(np.max(image))}]",
            (x + 5, y + 20),
            scale=0.44,
            color=(0, 220, 255),
            thickness=1,
        )
    return canvas


def single_frame(
    rgb: np.ndarray,
    tactile: Sequence[np.ndarray],
    *,
    header: str,
    rgb_title: str,
    tactile_title: str,
) -> np.ndarray:
    canvas = np.full((720, 1280, 3), 7, dtype=np.uint8)
    label(canvas, header, (18, 37), scale=0.82)
    canvas[52:708, 12:782] = panel(rgb, rgb_title, 770, 656)
    canvas[52:708, 792:1268] = tactile_mosaic(
        tactile, tactile_title, 476, 656
    )
    return canvas


def write_video(path: Path, frames: Iterator[np.ndarray], fps: float) -> int:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=None,
        ffmpeg_log_level="warning",
        output_params=["-movflags", "+faststart"],
    )
    count = 0
    try:
        for frame in frames:
            writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            count += 1
    finally:
        writer.close()
    if count == 0:
        raise RuntimeError(f"no frames written to {path}")
    return count
