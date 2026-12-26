"""Citrus-specific geometry and material parameters for the common stock solver."""

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.moving_stock import MovingStock

from .geometry import BLADE_LENGTH, BOTTOM, CENTERS, Stock


class FruitWorld(MovingStock):
    def __init__(
        self,
        worlds=1,
        *,
        pitch=0.0016,
        toughness=42.0,
        kerf=None,
        young=130000.0,
        mu=0.7,
        stock=None,
        placement=None,
    ):
        g = Stock(pitch) if stock is None else stock
        if placement is None:
            placement = np.c_[CENTERS, np.full(2, BOTTOM)]
        if g.pitch != pitch:
            raise ValueError("Mismatched stock pitch")
        super().__init__(
            worlds,
            stock=g,
            placement=placement,
            span=BLADE_LENGTH,
            fracture_scale=1.0 + np.float32(1.8) * g.rind.astype(np.float32),
            toughness=toughness,
            kerf=kerf,
            young=young,
            mu=mu,
        )
        self.rind = wp.array(g.rind, dtype=int)

    def carve(self, old, new, dt=None):
        """Preserve the historical citrus entry point for direct experiments."""
        super().carve(old, new)
