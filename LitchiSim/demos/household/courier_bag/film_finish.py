"""Finish the path-traced pictures like camera footage, in scene-linear light until the tone curve."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from litchisim.render.finish import LUMA, encoded, exposure


def tone(x, contrast, white=5.0, grey=0.18, start=0.45):
    """sRGB from scene light: contrast about middle grey, linear to ``start``, a shoulder that reaches 1 at ``white``."""
    x = grey * (np.maximum(x, 0.0) / grey) ** contrast
    top = 1.0 - np.exp(-(white - start) / (1.0 - start))
    shoulder = start + (1.0 - start) * (1.0 - np.exp(-np.maximum(x - start, 0.0) / (1.0 - start))) / top
    return encoded(np.where(x < start, x, shoulder))


def grade(samples, look, stops, index):
    """One finished 8-bit frame from its shutter samples (PNG paths): exposure, halation round the highlights, light
    falloff, saturation, the tone curve and grain, strongest in the mid tones and seeded by ``index``."""
    a = exposure(samples) * np.float32(2.0 ** stops)
    h, w = a.shape[:2]
    bright = np.maximum(a - 0.8, 0.0)
    glow = 0.6 * gaussian_filter(bright, (w / 480, w / 480, 0)) + 0.4 * gaussian_filter(bright, (w / 100, w / 100, 0), truncate=3)
    a = a + look["halation"] * glow * np.array([1.0, 0.72, 0.5], np.float32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = a * (1.0 - look["vignette"] * ((2 * x - w) ** 2 + (2 * y - h) ** 2) / (w * w + h * h))[..., None]
    luma = (a @ LUMA)[..., None]
    a = tone(luma + (a - luma) * look["saturation"], look["contrast"])
    rng = np.random.default_rng(1000 + index)
    grain = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), 0.6 * w / 1920)
    level = a @ LUMA
    a = a * 255 + (look["grain"] * grain / grain.std() * (0.35 + 2.6 * level * (1 - level)))[..., None]
    dither = rng.random((h, w, 1), np.float32) - 0.5             # against banding
    return np.clip(a + dither + 0.5, 0, 255).astype(np.uint8)
