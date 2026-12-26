"""Local changes in compliance and sliding friction as a sponge wets."""

import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import vec5

from .foam import REST_CAPACITY
from .scene import SPACING, N


@wp.kernel
def _wet_contacts(
    count: wp.array(dtype=int),
    flex: wp.array(dtype=wp.vec2i),
    element: wp.array(dtype=wp.vec2i),
    friction: wp.array(dtype=vec5),
    sliding: wp.array(dtype=float),
):
    i = wp.tid()
    if i >= count[0] or sliding[0] < 0.0:
        return
    for side in range(2):
        j = element[i][side]
        if flex[i][side] == 0 and j >= 0 and j < sliding.shape[0]:
            value = friction[i]
            value[0] = sliding[j]
            value[1] = sliding[j]
            friction[i] = value


class Response:
    def __init__(self, model, pores, wet_ratio, wet_friction):
        self.tet = pores.tet
        self.dry_matrix = model.flex_stiffness.copy().reshape(len(self.tet), -1)
        self.dry_mu = float(model.flex_friction[0, 0])
        self.wet_ratio = wet_ratio
        self.wet_mu = wet_friction
        self.scale = np.ones(len(self.tet))
        self.sliding = np.full(len(self.tet), self.dry_mu)
        self.active = False
        self.device_sliding = None

    def update(self, m, pores, immersion):
        """Update one native stiffness block per tetrahedron from the dry state."""
        sat = np.clip(pores.load.ravel() * (pores.load.size / REST_CAPACITY), 0.0, 1.0)
        fraction = sat[self.tet].mean(axis=1)
        self.scale = 1.0 + (self.wet_ratio - 1.0) * fraction
        m.flex_stiffness[:] = (self.dry_matrix * self.scale[:, None]).ravel()

        # Immersion and a free underside film can wet the interface long
        # before all internal pores fill. Use the film's local mean depth.
        surface = np.maximum(sat, immersion)
        depth = pores.stored / (SPACING[0] * SPACING[1])
        film = -np.expm1(-depth / 0.00010)
        surface[:: N[2]] += (1.0 - surface[:: N[2]]) * film
        wet = surface[self.tet].mean(axis=1)
        self.sliding = self.dry_mu + (self.wet_mu - self.dry_mu) * wet
        self.active = bool(np.any(self.sliding != self.dry_mu))

    def _filter(self, model, data):
        contact = data.contact
        wp.launch(_wet_contacts, data.naconmax, inputs=[
            data.nacon, contact.flex, contact.elem, contact.friction, self.device_sliding,
        ])

    def step(self, m, d):
        """Apply the wet material between Newton collision and constraint assembly."""
        if self.device_sliding is None:
            self.device_sliding = wp.empty(len(self.tet), dtype=float, device="cuda:0")
            mjcf.bind_contact_filter(m, d, self._filter)
        if self.active:
            self.device_sliding.assign(self.sliding)
        else:
            # A negative sentinel preserves the authored dry contact mixture.
            self.device_sliding.fill_(-1.0)
        mjcf.advance(m, d)
