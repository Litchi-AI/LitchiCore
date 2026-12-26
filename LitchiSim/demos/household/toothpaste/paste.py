"""Reservoir compression and pressure-driven mass flux at the inner end of the die."""

import math

import numpy as np

from litchisim.engine.backend.custom.hydraulics import bingham_tube_flow

from .scene import HEAD, HOLE, TIP, TOP, M

AREA = 0.00034
MODULUS = 40.0e9
BORE_LENGTH = 0.016
DENSITY = 1320.0
YIELD = 410.0
EXIT = math.pi * HOLE**2
OFFSET = np.array([HEAD, 0, TOP]) * M
WEIGHT = DENSITY * 9.81


class Reservoir:
    def __init__(self, viscosity):
        self.viscosity = viscosity
        self.emitted = 0.0

    def advance(self, dt, stroke, axis_z):
        pressure = max(0.0, (stroke * AREA - self.emitted) * MODULUS)
        head = -WEIGHT * TIP * M * axis_z
        rate = bingham_tube_flow(
            max(0.0, pressure + head), HOLE, BORE_LENGTH, YIELD, self.viscosity
        )
        self.emitted += rate * dt
        return stroke, pressure, head, rate, self.emitted
