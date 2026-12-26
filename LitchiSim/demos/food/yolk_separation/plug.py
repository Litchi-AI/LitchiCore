"""Reduced axial plug, unilateral mouth capture and constant-volume free surface."""

from math import pi

import numpy as np
from scipy.optimize import brentq

V = 14800.0  # mm^3
R = 11.3
AREA = pi * R**2


# z increases into the neck. Radius follows a PET preform that widens near the shoulder.
def bore(z):
    return R + 0.021 * np.maximum(z - 16, 0) ** 2


def shape(z, amount, mode, free, flat):
    # Volume coordinates are inverted independently above and below the rim.
    # Each free lobe has an ellipsoidal cap. The throat follows the hard wall.
    if mode == 0:
        a = np.linspace(0.0, 1.0, 87)
        h = 2 * flat
        zz = free - flat + h * a
        # Flattened basal film under a deformable vitelline membrane.
        w = np.clip((10.8 - flat) / 2.4, 0.0, 1.0)
        rr = (1 - w) * a * (1 - a) + w * (1 - a**1.56 - (1 - a) ** 12)
        rr *= V / (pi * np.trapezoid(rr, zz))
        return np.stack((np.sqrt(np.maximum(0, rr)), zz), 1)
    rem = max(0, min(V, V - amount))
    ring = R * min(1.0, (max(0.0, rem) / 1100.0) ** 0.5)

    # Below the throat: a truncated oblate spheroid, whose top ring meets the PET lip.
    def lower(h):
        v = np.linspace(0, 1, 45)
        rr = ring**2 * v + (h * 1.8) ** 2 * v * (1 - v)
        return rr, v * h

    def vol(rz):
        return pi * np.trapezoid(rz[0], rz[1])

    h = brentq(lambda h: vol(lower(h)) - rem, 0, 60)
    H = min(h, z)
    rr, yy = lower(H)
    if H < h:
        v = yy / H
        w = np.clip(rem / V, 0.0, 1.0) ** 1.5
        t = (1 - w) * v * (1 - v) + w * (1 - v**1.56 - (1 - v) ** 12)
        rr = ring**2 * v
        rr += t * (rem - vol((rr, yy))) / max(1.0e-8, pi * np.trapezoid(t, yy))
    sol = np.stack((np.sqrt(np.maximum(0, rr)), yy + z - H), 1)
    if amount <= 1.0e-7:
        return sol

    def upper(L):
        zz = np.linspace(0, L, 55)
        rr = np.minimum(bore(zz), R + np.maximum(0, zz - 16) * 0.41) ** 2
        rr = rr - (R * R - ring * ring) * np.maximum(0, 1 - zz / 4) ** 2
        rr *= 1.0 - (np.maximum(0, zz - max(0, L - 8.0)) / max(0.00001, min(L, 8))) ** 2
        return rr, zz

    L = brentq(lambda h: vol(upper(h)) - amount, 0.00000000001, 90)
    rr, yy = upper(L)
    return np.vstack((sol, np.stack((np.sqrt(np.maximum(0, rr[1:])), yy[1:] + z), 1)))
