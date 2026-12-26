"""Sonify the measured impulses and elastic mode shapes of the bars."""

import numpy as np


def ring(report, sample_rate=44100):
    signal = np.zeros(round(report["time_s"] * sample_rate))
    for i in range(report["hits"]):
        prefix = f"hit_{i}"
        start = round(report[prefix + "_s"] * sample_rate)
        t = np.arange(len(signal) - start) / sample_rate
        onset = 1 - np.exp(-t / 0.0008)
        for j, decay in enumerate((0.72, 0.29, 0.14)):
            frequency = report[f"{prefix}_mode_{j}_hz"]
            if frequency >= 0.48 * sample_rate:
                continue
            # Modal velocity after a point impulse, with fitted radiation and loss.
            velocity = (
                report[prefix + "_Ns"] * report[f"{prefix}_mode_{j}_participation"]
            )
            signal[start:] += (
                velocity
                * onset
                * np.exp(-t / decay)
                * np.cos(2 * np.pi * frequency * t)
                / (1.0 + j) ** 1.6
            )
    return 0.80 * np.tanh(2.4 * signal)
