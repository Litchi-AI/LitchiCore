"""Surface transport across the moving underside of a porous wash sponge."""

import numpy as np

from .scene import SPACING, N, R

CHANNELS = N[0] * N[1]
AREA = SPACING[0] * SPACING[1]


def underside(x):
    grid = x.reshape(*N, 3)[:, :, 0]
    u, v = np.gradient(grid, axis=(0, 1))
    n = -np.cross(u, v)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-8)
    # The film follows the rounded edge to its low point.
    outer = np.zeros(N[:2], bool)
    outer[:, [0, -1]] = True
    outer[[0, -1]] = True
    n[outer] = [0.0, 0.0, -1.0]
    return (grid + n * R).reshape(-1, 3)


class Runoff:
    def __init__(self, x, hz):
        index = np.arange(CHANNELS).reshape(*N[:2])
        self.a = np.r_[index[:-1].ravel(), index[:, :-1].ravel()]
        self.b = np.r_[index[1:].ravel(), index[:, 1:].ravel()]
        self.prev = underside(x)
        self.dt = 1 / hz
        self.vel = np.zeros(len(self.a))
        self.wetting = np.zeros(CHANNELS)
        self.open = np.zeros(CHANNELS, bool)
        self.supply = np.zeros(CHANNELS)

    def step(self, p, x):
        pos = underside(x)
        speed = (pos - self.prev) / self.dt
        self.prev = pos
        water = p.stored
        prev = water.copy()
        if p.pending > 0:
            # Larger local volumetric strain supplies more liquid. Give each
            # tetrahedron equal total weight, independent of its column.
            strain = np.maximum(0.0, 1 - p.J)
            comp = np.bincount(p.column, np.repeat(strain, 4)) / p.measure
            weights = comp**2
            water += p.pending * weights / max(weights.sum(), 1.0e-20)
            self.wetting += p.pending * weights / max(weights.sum(), 1.0e-20)
            p.pending = 0.0
        self.wetting *= np.exp(-self.dt / 1.64)
        if water.sum() < 1.0e-15:
            return np.c_[pos, speed, np.zeros(CHANNELS)]
        # Open pores wick a fraction of the remaining film back when
        # pressure drops. This transfers mass internally without loss.
        if p.void > 0:
            wick = min(water.sum(), p.void) * (-np.expm1(-self.dt / 0.47))
            returned = water * (wick / water.sum())
            water -= returned
            p.load[:, :, 0] += returned.reshape(N[:2])
        a, b = self.a, self.b
        dl = np.maximum(np.linalg.norm(pos[a] - pos[b], axis=1), 0.004)
        h = water / AREA
        z = pos[:, 2] + h
        slope = (z[a] - z[b]) / dl
        # Gravity-driven momentum on graph edges with viscous and surface drag.
        self.vel = (self.vel + 9.81 * self.dt * slope) / (1 + 13.0 * self.dt)
        source = np.where(self.vel > 0, a, b)
        target = np.where(self.vel > 0, b, a)
        mobile = np.maximum(0.0, water - 0.045e-6)
        transfer = mobile[source] * np.minimum(0.24, np.abs(self.vel) * self.dt / dl)
        incoming = np.bincount(target, transfer, minlength=CHANNELS)
        water += incoming - np.bincount(source, transfer, minlength=CHANNELS)
        momentum = (pos[b] - pos[a]) * ((self.vel / dl) * transfer)[:, None]
        tangent = np.column_stack(
            [np.bincount(target, j, minlength=CHANNELS) for j in momentum.T]
        )
        speed += 0.35 * tangent / (incoming[:, None] + 1.0e-9)
        # At a downslope turn the film can drain further, pool or break into
        # drops. A deep local film sustains a connected thread by hysteresis.
        dh = (pos[a, 2] - pos[b, 2]) / dl
        downhill = np.zeros(CHANNELS)
        np.maximum.at(downhill, a, dh)
        np.maximum.at(downhill, b, -dh)
        spill = np.maximum(0.0, water - 0.05e-6)
        rim = 2 * np.pi * 0.0038 * 0.041 / (1000 * 9.81)
        head = rim + AREA * 0.006 * np.minimum(0.78, downhill)
        self.supply += (-np.expm1(-self.dt / 0.028)) * (
            np.maximum(0.0, water - prev) / self.dt - self.supply
        )
        self.open |= (spill > head + rim * 1.25) | (
            (self.supply > 4.2e-6) & (spill > head)
        )
        self.open &= spill > 0.46 * head
        thread = np.maximum(0.0, spill - 0.42 * head)
        drops = (~self.open) & (spill > head) & (downhill < 0.08)
        # Wetting over a rim favours drop release at low flux. The time
        # to drain is finite even when the supply suddenly stops.
        rapid = self.open | ((spill > head) & (spill > 0.21e-6))
        out = np.where(
            rapid, thread * (-np.expm1(-self.dt / 0.017)), np.where(drops, rim, 0.0)
        )
        water -= out
        speed[:, 2] -= np.where(
            rapid, 0.082 + np.sqrt(np.maximum(out, 0.0) / self.dt) * 39.0, 0.038
        )
        return np.c_[pos, speed, out]
