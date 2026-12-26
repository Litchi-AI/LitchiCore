"""Short, impulse-driven steel clicks for playback."""

import subprocess

import imageio_ffmpeg
import numpy as np

RATE = 48000


def clicks(data):
    t = data["time"]
    impulse = data["impulse"]
    track = np.zeros(round(t[-1] * RATE))
    rng = np.random.default_rng(89)
    # The four interfaces are spatially distinct. Integrate split peaks
    # once per contact, excluding the low steady pressure during lifting.
    for pair in range(impulse.shape[1]):
        row = impulse[:, pair]
        active = np.flatnonzero(row > 0.0018)
        if not active.size:
            continue
        for event in np.split(active, np.flatnonzero(np.diff(active) > 1) + 1):
            total = row[event].sum()
            if total < 0.004:
                continue
            start = round(RATE * t[event[0]])
            n = min(len(track) - start, round(RATE * 0.145))
            if n <= 0:
                continue
            u = np.arange(n) / RATE
            # The attack comes from the impact log. Resonances are illustrative.
            noise = rng.normal(size=n)
            pulse = 0.40 * np.diff(noise, prepend=0) * np.exp(-u / 0.00056)
            for hz, weight, decay in [
                (1178, 0.19, 0.015),
                (2467, 0.45, 0.0065),
                (4290, 0.29, 0.012),
                (8121, 0.18, 0.0036),
            ]:
                phase = 2 * np.pi * u * hz * (1 + 0.006 * pair)
                pulse += weight * np.sin(phase) * np.exp(-u / decay)
            track[start : start + n] += (total / 0.18) ** 0.83 * pulse
    return 0.72 * np.tanh(track * 0.58)


def mix(movie, data):
    dest = movie.parent / "newtons-cradle.mp4"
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
    subprocess.run(cmd, input=clicks(data).astype("<f4").tobytes(), check=True)
    return dest
