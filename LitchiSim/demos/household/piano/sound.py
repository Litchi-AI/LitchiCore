"""Digital piano voice. The only input is the measured hammer record."""

import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from scipy import signal
from scipy.io import wavfile

from .verify import events

RATE = 48000
SAMPLES = Path(__file__).resolve().parents[3] / "data/runtime/piano"
ROOTS = {48: "C3", 51: "Ds3", 54: "Fs3", 60: "C4", 63: "Ds4", 66: "Fs4"}


@lru_cache(None)
def voice(note):
    root = min(ROOTS, key=lambda x: abs(note - x))
    path = SAMPLES / (ROOTS[root] + ".mp3")
    raw = subprocess.check_output(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            path,
            "-t",
            "3.5",
            "-ar",
            str(RATE),
            "-ac",
            "2",
            "-f",
            "f32le",
            "-",
        ]
    )
    a = np.frombuffer(raw, np.float32).reshape(-1, 2)
    start = max(0, np.where(abs(a).max(axis=1) > 0.013 * abs(a).max())[0][0] - 36)
    a = a[start:, :].astype(float)
    a /= np.sqrt(np.mean(a[:12000] ** 2))
    if note != root:
        a = signal.resample(a, round(len(a) * 2 ** ((root - note) / 12)), axis=0)
    return a


def audio(d):
    length = round(len(d["poses"]) / int(d["hz"]) * RATE)
    out = np.zeros((length, 2))
    for hit in events(d):
        v = hit["speed_mps"]
        note = hit["note"]
        start = round(hit["time_s"] * RATE)
        hold = hit["off_s"] - hit["time_s"]
        a = voice(note)[: min(length - start, round((hold + 0.87) * RATE))]
        t = np.arange(len(a)) / RATE
        # The damper closes at the return sensor. Treble dies away faster.
        env = np.exp(-np.maximum(t - hold, 0) * (9.4 + 0.146 * (note - 48)))
        env *= np.minimum(1.0, t / 0.0011)
        gain = 0.047 * (v / 0.155) ** 1.48
        # Softer strokes lose some brightness.
        b = signal.sosfilt(
            signal.butter(
                2, np.clip(1050 + v * 32000, 1800, 12000), fs=RATE, output="sos"
            ),
            a,
            axis=0,
        )
        pan = np.clip((note - 57) * 0.013, -0.35, 0.35)
        out[start : start + len(a)] += b * (gain * env)[:, None] * [1 - pan, 1 + pan]
    mix = out.copy()
    for delay, weight in [
        (0.019, 0.07),
        (0.036, 0.081),
        (0.057, 0.041),
        (0.073, 0.031),
        (0.106, 0.025),
        (0.13, 0.018),
        (0.175, 0.011),
    ]:
        n = round(delay * RATE)
        mix[n:] += out[:-n, ::-1] * weight
    mix[-4800:] *= np.linspace(1, 0, 4800)[:, None]
    return 0.924 * np.tanh(1.19 * mix)


def write(folder, d):
    path = Path(folder) / "piano.wav"
    wavfile.write(path, RATE, (audio(d) * 32767).astype("int16"))
    return path


def mux(video, sound):
    path = sound.with_suffix(".mp4")
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-n",
            "-v",
            "error",
            "-i",
            video,
            "-i",
            sound,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            path,
        ],
        check=True,
    )
    return path
