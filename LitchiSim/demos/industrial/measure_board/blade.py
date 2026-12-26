"""Timoshenko tip compliance as a function of the length paid out."""

from functools import lru_cache

import numpy as np

from litchisim.engine.backend.custom.beam import SupportedBeam

from .scene import FREE, PORT, M, frame


@lru_cache(maxsize=4)
def response(rigidity=0.042):
    spans = (
        np.r_[np.arange(2, 10, 0.25), np.arange(10, 32, 0.5), np.arange(32, 514, 2)]
        * 0.001
    )
    # Resolve the bending moment between the two supports, even at short payout.
    rear = np.linspace(-0.016, 0.0, 16, endpoint=False)
    k = []
    shapes = []
    for span in spans:
        # Back roller and the steel outlet support the deployed strip.
        x = np.r_[rear, np.linspace(0.0, span, 33)]
        b = SupportedBeam(
            x, (0, len(rear)), bending_rigidity_nm2=rigidity, shear_rigidity_n=8.0e4
        )
        forces = np.zeros_like(x)
        forces[-1] = 1.0
        y = b.solve(forces).deflection_m[len(rear) :]
        shapes.append(y / y[-1])
        k.append(span**2 / y[-1])
    return spans, np.array(k), np.gradient(k, spans), np.array(shapes)


def elastic(d, table):
    x, k, g, _ = table
    span = FREE + d.qpos[74]
    pitch = d.qpos[73]
    # Gradient of the same pitch energy with respect to angle and payout.
    d.qfrc_applied[71] = -np.interp(span, x, k) * pitch
    d.qfrc_applied[72] = -0.5 * np.interp(span, x, g) * pitch**2


def axis(d, case, blade):
    b, Q = frame(d, case)
    x, A = frame(d, blade)
    return b + Q @ (M * PORT), x + A[:, 0] * FREE, A[:, 1], Q[:, 2]


def centerline(bounds, table, frac):
    base, tip, _width, up = bounds
    chord = tip - base
    length = np.linalg.norm(chord)
    spans, _, _, profiles = table
    j = np.clip(np.searchsorted(spans, length), 1, len(spans) - 1)
    a = np.clip((length - spans[j - 1]) / (spans[j] - spans[j - 1]), 0, 1)
    curve = profiles[j - 1] * (1.0 - a) + profiles[j] * a
    u = np.asarray(frac)
    dy = np.interp(u, np.linspace(0, 1, len(curve)), curve) - u
    return base + u[..., None] * chord + dy[..., None] * (chord @ up) * up
