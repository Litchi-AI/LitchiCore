"""Illustrative contact audio from the force and hinge velocity traces."""

import numpy as np
from scipy.signal import find_peaks, lfilter

RATE = 48000


def clicks(a, times, fps=25):
    rng = np.random.default_rng(157)
    track = np.zeros(len(times) * (RATE // fps))

    def when(k):
        return np.interp(a["time"][k], times, np.arange(len(times))) / fps

    def hit(k, amp, pitch, decay, noise):
        if not times[0] <= a["time"][k] <= times[-1]:
            return
        start = round(when(k) * RATE)
        n = min(len(track) - start, int(6 * decay * RATE))
        u = np.arange(n) / RATE
        rush = lfilter([0.48, 0.34, 0.18], [1.0], rng.normal(size=n))
        y = noise * rush * np.exp(-u / (0.3 * decay))
        for ratio, wt in [(1, 0.48), (1.63, 0.32), (2.63, 0.17), (4.51, 0.12)]:
            y += (
                wt
                * np.sin(2 * np.pi * pitch * ratio * u)
                * np.exp(-u * np.sqrt(ratio) / decay)
            )
        track[start : start + n] += amp * y * np.minimum(u * 9000, 1.0)

    # The sprung lever decelerates as it reaches the stop.
    stop = np.diff(a["motion"][:, 0])
    for k in find_peaks(stop, height=1.3, distance=260)[0]:
        hit(k, 0.43, 574, 0.016, 1.42)
    for ch, limit, pitch, amp, noise in [
        (0, 1.1, 210, 0.075, 0.7),
        (3, 1.0, 913, 0.47, 1.05),
        (4, 1.0, 496, 0.36, 0.76),
        (5, 1.3, 243, 0.42, 0.71),
        (6, 1.3, 375, 0.32, 0.94),
    ]:
        y = a["signal"][:, ch]
        for k in find_peaks(y, height=limit, distance=860 if ch == 0 else 115)[0]:
            hit(
                k,
                amp * min(1, np.sqrt(y[k] / (4 if ch == 0 else 20))),
                pitch,
                0.024,
                noise,
            )
    # A quiet rustle follows cord load, in playback time.
    u = np.arange(len(track)) / RATE
    trace = np.interp(
        np.interp(u * fps, np.arange(len(times)), times), a["time"], a["signal"][:, 7]
    )
    envelope = lfilter([0.004], [1, -0.996], np.sqrt(trace.clip(min=0)))
    hiss = lfilter([1.0, -0.83], [1.0, -0.26], rng.normal(size=len(u)))
    track += 0.027 * envelope * hiss
    return 0.77 * np.tanh(1.9 * track)
