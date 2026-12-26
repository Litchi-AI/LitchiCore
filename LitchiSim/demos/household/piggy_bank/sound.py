"""Optional impact sound design from native contact traces, in edit time."""

import subprocess

import imageio_ffmpeg
import numpy as np
from scipy.signal import find_peaks, lfilter

from .simulate import FPS

RATE = 48000


def impacts(data, frames, cut):
    """Damped modes and short noise bursts. No sampled sound or physics feedback."""
    trace = data["trace"]
    rng = np.random.default_rng(417)
    track = np.zeros(len(frames) * (RATE // 25))

    def strike(t0, gain, pitch, decay, noise):
        start = round(t0 * RATE)
        n = min(round(decay * RATE * 6), len(track) - start)
        if n <= 0:
            return
        t = np.arange(n) / RATE
        wave = np.zeros(n)
        for freq, weight in [(1.0, 1.0), (1.59, 0.59), (2.18, 0.46), (3.74, 0.2)]:
            phase = 2 * np.pi * t * freq * pitch * rng.uniform(0.98, 1.02)
            wave += weight * np.sin(phase) * np.exp(-t * np.sqrt(freq) / decay)
        click = lfilter([0.45, 0.26, 0.15, 0.14], [1.0], rng.normal(size=n))
        wave += noise * click * np.exp(-t / (0.18 * decay))
        track[start : start + n] += gain * wave * np.minimum(1.0, t * 8500)

    times = trace[:, 0]
    hit = np.flatnonzero(trace[:, 3] > 0.05)
    if not len(hit):
        return track
    first = times[hit[0]]
    for a, b in [(0, cut), (cut, len(frames))] if cut else [(0, len(frames))]:
        source = frames[a:b] / FPS

        def at(t, a=a, b=b, source=source):
            return (a + np.interp(t, source, np.arange(b - a))) / 25.0

        tone = 0.61 if a else 1.0
        peak = trace[:, 3].max()
        energy = min(1.0, np.sqrt(peak / 78.0))
        strike(at(first), energy, 137 * tone, 0.062 / tone, 2.0)
        strike(at(first), 0.29 * energy, 718 * tone, 0.029 / tone, 2.6)
        for t in data["failure"]:
            if t >= first:
                strike(at(t), 0.029, rng.uniform(1150, 2960) * tone, 0.009 / tone, 4.5)
        # Separate the dull table, pottery and bright coin transients.
        for channel, limit, pitch, amp, tau in (
            (4, 5.0, 305, 0.124, 0.028),
            (5, 2.0, 1480, 0.092, 0.039),
            (7, 1.0, 3050, 0.093, 0.067),
            (8, 3.0, 2260, 0.057, 0.043),
        ):
            x = trace[:, channel]
            peaks = find_peaks(x, prominence=limit, distance=0.009 * int(data["hz"]))[0]
            for j in peaks:
                if first <= times[j] <= source[-1]:
                    level = amp * min(1.6, np.sqrt(x[j] / (2 * limit)))
                    strike(
                        at(times[j]),
                        level,
                        pitch * rng.uniform(0.74, 1.24) * tone,
                        tau * rng.uniform(0.65, 1.15) / tone,
                        1.22,
                    )
    for delay, gain in ((0.014, 0.094), (0.023, 0.072), (0.041, 0.048), (0.067, 0.021)):
        n = int(RATE * delay)
        track[n:] += gain * track[:-n]
    return 0.48 * np.tanh(track * 0.57)


def mix(movie, data, frames, cut):
    samples = impacts(data, frames, cut)
    dest = movie.parent / "piggy-bank.mp4"
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-i",
        str(movie),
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
        str(dest),
    ]
    subprocess.run(cmd, input=samples.astype("<f4").tobytes(), check=True)
    return dest
