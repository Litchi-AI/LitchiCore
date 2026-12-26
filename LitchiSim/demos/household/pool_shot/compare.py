"""Aligned overhead replay from two 50 Hz pose sequences, played at 25 fps."""

import subprocess
from pathlib import Path

import imageio_ffmpeg


def side_by_side(left, right, output):
    if Path(output).exists():
        raise FileExistsError(output)
    layout = (
        "[0:v]crop=638:720:320:0,pad=642:720:0:0:color=0x10191a[l];"
        "[1:v]crop=638:720:322:0[r];[l][r]hstack=inputs=2[v]"
    )
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-i",
            str(left),
            "-i",
            str(right),
            "-filter_complex",
            layout,
            "-map",
            "[v]",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )


def main():
    import argparse

    import numpy as np

    from .look import shoot

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("shot", "miss", "output", "renderer-python"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    records = []
    for folder in (args.shot, args.miss):
        with np.load(folder / "record.npz") as r:
            records.append(dict(r))
    if not np.allclose(records[0]["poses"][0, 65:], records[1]["poses"][0, 65:]):
        parser.error("The two shots must start from matching ball layouts")
    args.output.mkdir(parents=True, exist_ok=False)
    films = []
    for name, d in zip(("shot", "miss"), records, strict=True):
        path = args.output / name
        shoot(
            d,
            path,
            args.renderer_python,
            frames=np.arange(118, 207),
            width=1280,
            spp=12,
            overhead=True,
        )
        films.append(path / "screen/demo.mp4")
    side_by_side(*films, args.output / "compare.mp4")


if __name__ == "__main__":
    main()
