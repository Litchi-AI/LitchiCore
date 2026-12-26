"""Clear winter-morning sky as a lat-long HDR image (Preetham, Shirley and Smits 1999, plus thin cirrus).

The sun's disc is left out: ``build_set.py`` adds it as a distant light. The lower half is sunlit snow, so
surfaces facing down receive the light a snow-covered ground returns.
"""
from __future__ import annotations

import numpy as np

from parts import fbm, smooth

TURBIDITY = 2.6
HEIGHT, WIDTH = 512, 1024
# Per channel of xyY, the Perez coefficients A to E: (per turbidity, constant).
PEREZ = {"Y": ((0.1787, -1.4630), (-0.3554, 0.4275), (-0.0227, 5.3251), (0.1206, -2.5771), (-0.0670, 0.3703)),
         "x": ((-0.0193, -0.2592), (-0.0665, 0.0008), (-0.0004, 0.2125), (-0.0641, -0.8989), (-0.0033, 0.0452)),
         "y": ((-0.0167, -0.2608), (-0.0950, 0.0092), (-0.0079, 0.2102), (-0.0441, -1.6537), (-0.0109, 0.0529))}
# Zenith chromaticity: powers 2 to 0 of the turbidity by powers 3 to 0 of the sun's zenith angle.
ZENITH = {"x": ((0.00166, -0.00375, 0.00209, 0.0), (-0.02903, 0.06377, -0.03202, 0.00394),
                (0.11693, -0.21196, 0.06052, 0.25886)),
          "y": ((0.00275, -0.00610, 0.00317, 0.0), (-0.04214, 0.08970, -0.04153, 0.00516),
                (0.15346, -0.26756, 0.06670, 0.26688))}
XYZ_TO_RGB = np.array([(3.2406, -1.5372, -0.4986), (-0.9689, 1.8758, 0.0415), (0.0557, -0.2040, 1.0570)])


def sky_image(sun):
    """RGB radiance, row 0 at the zenith; ``sun`` is the unit direction towards the sun (world, z up)."""
    theta, phi = np.meshgrid((np.arange(HEIGHT) + 0.5) / HEIGHT * np.pi, (np.arange(WIDTH) + 0.5) / WIDTH * 2 * np.pi,
                             indexing="ij")
    d = np.stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), -1)
    to_sun = np.arccos(np.clip(d @ sun, -1, 1))
    sun_zenith, t = float(np.arccos(sun[2])), TURBIDITY
    chi = (4 / 9 - t / 120) * (np.pi - 2 * sun_zenith)
    zenith = {name: np.array([t * t, t, 1]) @ np.array(m) @ sun_zenith ** np.arange(3, -1, -1) for name, m in ZENITH.items()}
    zenith["Y"] = (4.0453 * t - 4.9710) * np.tan(chi) - 0.2155 * t + 2.4192

    def channel(name):
        a, b, c, d, e = (slope * t + constant for slope, constant in PEREZ[name])

        def f(theta, gamma):
            return ((1 + a * np.exp(b / np.maximum(np.cos(theta), 0.03)))
                    * (1 + c * np.exp(d * gamma) + e * np.cos(gamma) ** 2))
        return zenith[name] * f(np.minimum(theta, np.radians(89.5)), to_sun) / f(0.0, sun_zenith)

    Y, x, y = map(channel, "Yxy")
    rgb = np.maximum(np.stack((x / y * Y, Y, (1 - x - y) / y * Y), -1) @ XYZ_TO_RGB.T, 0.0)
    # thin cirrus on a plane far above, brighter towards the sun
    k = 1.0 / np.maximum(d[..., 2], 0.06)
    u, v = d[..., 0] * k, d[..., 1] * k
    veil = fbm(u * 0.8 + 3, v * 2.4, 0, 51, 5) + 0.35 * fbm(u * 3, v * 9, 1, 52, 4)
    veil = (0.42 * smooth(0.05, 0.75, veil) * smooth(0.04, 0.25, d[..., 2]))[..., None]
    glow = Y.mean() * (1.5 + 2.2 * np.exp(-to_sun * 1.6))
    rgb = rgb * (1 - veil) + veil * glow[..., None] * np.array([1.02, 1.0, 0.98])
    rgb[HEIGHT // 2:] = np.array([0.80, 0.86, 0.95]) * rgb[:HEIGHT // 2].mean() * 1.1
    return rgb / Y.mean()


def write_hdr(path, rgb):
    """Uncompressed Radiance RGBE."""
    rgb = rgb.astype(np.float32)
    exponent = np.ceil(np.log2(np.maximum(rgb.max(-1, keepdims=True), 1e-9)))
    pixels = np.concatenate((np.clip(rgb / np.exp2(exponent) * 256.0, 0, 255), exponent + 128), -1).astype(np.uint8)
    path.write_bytes(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {HEIGHT} +X {WIDTH}\n".encode() + pixels.tobytes())
