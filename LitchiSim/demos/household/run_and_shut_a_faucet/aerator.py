"""Deterministic volume sampling of the solved valve signal, in SI units."""

import numpy as np

from .basin import ENAMEL_PROFILE, NOZZLE

# The spout swivels independently of the lever and tap mount.
YAW = 47.0
PIVOT = np.array([0.0, 0.103, 0.0])
REACH = PIVOT[1] - NOZZLE[1]
ORIGIN = PIVOT + [
    REACH * np.sin(np.deg2rad(YAW)),
    -REACH * np.cos(np.deg2rad(YAW)),
    NOZZLE[2],
]
RINGS = np.array(ENAMEL_PROFILE[:-2])  # stop at the lip


# The elliptical normalized radius of the 96-sided enamel section.
def radii(xyz):
    return np.hypot(xyz[:, 0], (xyz[:, 1] + 0.065) / 0.79)


def basin(r):
    return np.interp(r, RINGS[:, 0], RINGS[:, 1])


def sample(rate, dt, rated, spacing, seed=418):
    """Round particle count once for the entire episode and conserve the exact measured volume."""
    volume = np.cumsum(rate) * dt
    count = round(volume[-1] / spacing**3)
    if count < 1:
        raise ValueError("Faucet did not discharge a particle volume")
    dV = volume[-1] / count
    cum = np.r_[0.0, volume]
    time = np.interp((np.arange(count) + 0.5) * dV, cum, np.arange(len(cum)) * dt)
    q = np.interp(time, np.arange(len(rate)) * dt, rate)
    # The screen and aerator retain their original rated capacity.
    flow = q / rated
    # The opening supplies several fine streams at the screen. Shrink the wetted
    # outlet at low flow. Use a staggered disk sequence instead of flat pulse sheets.
    rng = np.random.default_rng(seed)
    i = np.arange(count)
    u = (0.5 + i * 0.7548776662466927) % 1.0
    ang = (0.5 + i * 0.5698402909980532) % 1.0 * 2 * np.pi
    nozzle_radius = 0.00718 * flow**0.23
    r = nozzle_radius * np.sqrt(u)
    radial = np.stack([np.cos(ang), np.sin(ang)], 1)
    x = ORIGIN + np.c_[radial * r[:, None], np.full(count, -0.00022)]
    x[:, :2] += rng.normal(0, 0.024 * spacing, (count, 2))
    # Statistical microbubble packet. The load is gas volume / liquid volume.
    # Nonuniform mixing along the aerator channels, no gas injection at trickle.
    mix = np.clip(
        0.91
        + 0.2 * np.sin(3 * ang + time * 61)
        + 0.1 * np.sin(9 * ang - 85 * time)
        + rng.normal(0, 0.27, count),
        0.1,
        1.55,
    )
    beta = 0.154 * flow**1.65 * mix * (0.42 + 0.72 * np.sqrt(1.0 - u))
    speed = q * (1 + 0.135 * flow**1.65) / (np.pi * nozzle_radius**2)
    v = np.zeros_like(x)
    # A slight inward slant and irregular aperture momentum seed the jet breakup.
    v[:, :2] = -(0.016 * flow**0.5)[:, None] * radial * np.sqrt(u)[:, None]
    v[:, :2] += (
        rng.normal(0, 0.012, (count, 2))
        + np.c_[0.004 * np.sin(73 * time), 0.004 * np.cos(53 * time)]
    )
    v[:, 2] = -speed * (
        1.0 + 0.012 * rng.standard_normal(count) + 0.010 * np.sin(time * 90 + ang * 3)
    )
    # Each bubble packet samples a polydisperse diameter, not a display sphere.
    radius = np.clip(rng.lognormal(np.log(0.000157), 0.48, count), 0.000055, 0.00039)
    # Drag-corrected Stokes rise speed in water; only applied in supported liquid.
    slip = 2.0 * 9.81 * radius**2 / (9.0 * 1.0e-6)
    for _ in range(12):
        slip = (2.0 * 9.81 * radius**2 / (9.0 * 1.0e-6)) / (
            1.0 + 0.15 * (2.0 * radius * slip / 1.0e-6) ** 0.687
        )
    return dV, time, x, v, np.c_[radius, beta, slip], np.arange(count, dtype=np.int32)
