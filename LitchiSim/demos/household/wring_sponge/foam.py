"""Pore volume and compressive resistance of the open-cell material."""

import numpy as np

from .scene import SPACING, N

REST_CAPACITY = 207.51e-6
WATER_DENSITY = 1000.0


def cross(a, b):
    return np.stack(
        (
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        ),
        axis=1,
    )


class Pores:
    def __init__(self, m, d):
        self.tet = m.flex_elem.reshape(-1, 4)
        self.ids = self.tet.flatten()
        self.rest = d.flexvert_xpos.copy()
        self.n = self.rest.size
        x = self.rest[self.tet]
        self.v0 = np.linalg.det(x[:, 1:] - x[:, :1]) / 6.0
        self.grad = np.empty_like(x)
        self.J = np.ones(len(x))
        self.k = 27000
        self.load = np.zeros(N)
        self.fluid_force = np.zeros_like(self.rest)
        self.capacity = REST_CAPACITY
        self.dt = m.opt.timestep
        self.m = m
        self.dry = m.body_mass[m.flex_vertbodyid].sum()
        self.stored = np.zeros(N[0] * N[1])
        self.pending = 0.0
        self.column = self.ids // N[2]
        self.measure = np.bincount(self.column)

    @property
    def water(self):
        return self.load.sum()

    def wick(self, dt):
        # Pairwise flux in material coordinates. No exchange at free edges.
        if not self.load.any():
            return
        for axis, spacing in enumerate(SPACING):
            a = np.swapaxes(self.load, 0, axis)
            flux = np.diff(a, axis=0) * (0.0016 * dt / spacing**2)
            a[:-1] += flux
            a[1:] -= flux

    def apply(self, d):
        x = self.rest + d.qpos[-self.n :].reshape(-1, 3)
        v = x[self.tet]
        a, b, c = (v[:, 1:] - v[:, :1]).transpose(1, 0, 2)
        g = self.grad
        g[:, 1] = cross(b, c) / 6
        g[:, 2] = cross(c, a) / 6
        g[:, 3] = cross(a, b) / 6
        g[:, 0] = -g[:, 1] - g[:, 2] - g[:, 3]
        self.J = np.einsum("ij,ij->i", a, g[:, 1]) / self.v0
        self.ratio = float(self.J.mean())
        # The connected pore space fills before compression raises liquid pressure.
        self.capacity = max(0.0, REST_CAPACITY + 310.0e-6 * (self.ratio - 1.0))
        water = self.water
        self.void = max(0.0, self.capacity - water)
        excess = max(0.0, water - self.capacity)
        self.pressure = 3800 * excess / 200.0e-6
        dv = excess * (-np.expm1(-self.dt / 0.266))
        if dv:
            self.load *= 1.0 - dv / water
        self.pending += dv
        p = np.sign(self.v0) * (
            self.k * np.maximum(0, 0.52 - self.J)
            + 48000 * np.maximum(0.0, 0.27 - self.J)
            + self.pressure
        )
        f = (p[:, None, None] * g).reshape(-1, 3)
        d.qfrc_applied[-self.n :].reshape(-1, 3)[:] = (
            self.fluid_force + np.column_stack([np.bincount(self.ids, w) for w in f.T])
        )

    def change_mass(self):
        # Each node is an independent point mass with three Cartesian slides.
        m = self.m
        b = m.flex_vertbodyid
        retained = self.load + self.stored.reshape(*N[:2], 1) / N[2]
        mass = self.dry / len(b) + WATER_DENSITY * retained.ravel()
        m.body_mass[b] = mass
        m.body_subtreemass[b] = mass
        m.body_invweight0[b, 0] = 1.0 / mass
        m.dof_M0[-self.n :] = np.repeat(mass, 3)
        m.dof_invweight0[-self.n :] = np.repeat(1.0 / mass, 3)
