"""Render solved bar strikes, then add their synchronized free-decay sound."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import numpy as np

from litchisim.render.ovrtx.rigid_preview import main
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


if __name__ == "__main__":
    add_audio(main("play-a-chime-phrase"))
