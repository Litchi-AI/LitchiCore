"""Barcode labels and the scanner-to-cabinet command boundary."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np


_LEFT = (
    "0001101", "0011001", "0010011", "0111101", "0100011",
    "0110001", "0101111", "0111011", "0110111", "0001011",
)
_PARITY = (
    "LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG",
    "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL",
)


def barcode_bars(code: str) -> tuple[tuple[int, int], ...]:
    """Return the EAN-13 black runs as (start, width) in a 113-module label."""
    if not isinstance(code, str) or len(code) != 13 or any(c not in "0123456789" for c in code):
        raise ValueError(f"expected a 13-digit EAN-13 barcode, got {code!r}")
    digits = tuple(map(int, code))
    if sum(d * (1 + 2 * (i % 2)) for i, d in enumerate(digits)) % 10:
        raise ValueError(f"invalid EAN-13 check digit for {code}")
    invert = str.maketrans("01", "10")
    left = [_LEFT[d] for d in digits[1:7]]
    left = "".join(
        bits if parity == "L" else bits.translate(invert)[::-1]
        for bits, parity in zip(left, _PARITY[digits[0]], strict=True)
    )
    right = "".join(_LEFT[d].translate(invert) for d in digits[7:])
    modules = "0" * 11 + "101" + left + "01010" + right + "101" + "0" * 7
    bars = []
    start = 0
    for bit, run in groupby(modules):
        width = len(tuple(run))
        if bit == "1":
            bars.append((start, width))
        start += width
    return tuple(bars)


@dataclass(frozen=True)
class PutCommand:
    barcode: str
    slot_id: int


class BarcodeScanner:
    """Simulate a reader that returns label data after an uninterrupted dwell."""

    def __init__(self, center, half_extent, dwell_s, routes: dict[str, int],
                 axis=(0., 0., 1.), view_angle_deg=33.):
        self.center = np.asarray(center, dtype=float)
        self.half_extent = np.asarray(half_extent, dtype=float)
        self.dwell_s = float(dwell_s)
        self.routes = routes.copy()
        self.axes = np.atleast_2d(np.asarray(axis, dtype=float))
        self.axes /= np.linalg.norm(self.axes, axis=1, keepdims=True)
        self.min_cos = np.cos(np.deg2rad(view_angle_deg))
        self.reset()

    def reset(self):
        self._candidate = None
        self._elapsed = 0.0
        self.command = None

    def observe(self, barcode, label_center, label_normal, held, dt) -> PutCommand | None:
        if self.command is not None:
            return self.command
        in_range = np.all(np.abs(np.atleast_2d(label_center) - self.center) <= self.half_extent, axis=1)
        facing_reader = (np.atleast_2d(label_normal) @ self.axes.T >= self.min_cos).any(axis=1)
        if not (held and np.any(in_range & facing_reader)):
            self.reset()
            return None
        if barcode != self._candidate:
            self._candidate = barcode
            self._elapsed = 0.0
        self._elapsed += dt
        if self._elapsed + 1e-9 >= self.dwell_s:
            if barcode not in self.routes:
                raise ValueError(f"cabinet has no destination for barcode {barcode}")
            self.command = PutCommand(barcode, self.routes[barcode])
        return self.command
