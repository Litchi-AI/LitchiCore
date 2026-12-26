"""Irreversible mixed-mode cohesive links between cap and retained band."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class BridgeMaterial:
    count: int = 12
    radius_m: float = 0.0153
    rest_length_m: float = 0.001
    stiffness_N_m: float = 2500.0
    peak_force_N: float = 2.5
    fracture_energy_J: float = 0.003

    def __post_init__(self):
        values = (self.radius_m, self.rest_length_m, self.stiffness_N_m,
                  self.peak_force_N, self.fracture_energy_J)
        if (isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 3
                or not all(math.isfinite(v) and v > 0 for v in values)):
            raise ValueError('bridge count >= 3 and finite positive material parameters are required')
        if self.failure_separation_m <= self.elastic_limit_m:
            raise ValueError('fracture energy must exceed peak elastic energy')

    @property
    def elastic_limit_m(self):
        return self.peak_force_N / self.stiffness_N_m

    @property
    def failure_separation_m(self):
        return 2 * self.fracture_energy_J / self.peak_force_N


class CohesiveBridges:
    """Bilinear traction/separation; failure follows displacement, never time.

    The vector displacement is relative to the initial bridge vector, so its
    transverse components load shear and its axial component loads opening.
    The effective mixed-mode stiffness is isotropic and illustrative.
    """

    def __init__(self, material: BridgeMaterial):
        self.material = material
        self.maximum_separation = np.zeros(material.count)
        self.damage = np.zeros(material.count)
        self.dissipated_energy = np.zeros(material.count)
        self.stored_energy_J = 0.0

    def forces(self, displacement):
        displacement = np.asarray(displacement, dtype=float)
        if displacement.shape != (self.material.count, 3) or not np.isfinite(displacement).all():
            raise ValueError('one finite three-vector per bridge is required')
        p = self.material
        separation = np.linalg.norm(displacement, axis=1)
        self.maximum_separation = np.maximum(self.maximum_separation, separation)
        kappa = np.minimum(self.maximum_separation, p.failure_separation_m)
        d0, df = p.elastic_limit_m, p.failure_separation_m
        softening = kappa > d0
        damage = np.zeros(p.count)
        damage[softening] = df * (kappa[softening] - d0) / (kappa[softening] * (df - d0))
        self.damage = np.maximum(self.damage, np.clip(damage, 0, 1))
        self.damage[self.maximum_separation >= df] = 1.0
        force = -(1 - self.damage[:, None]) * p.stiffness_N_m * displacement
        work = 0.5 * p.stiffness_N_m * kappa**2
        u = kappa[softening]
        work[softening] = (0.5 * p.peak_force_N * d0 + p.peak_force_N / (df - d0)
                           * (df * (u - d0) - 0.5 * (u*u - d0*d0)))
        stored_at_maximum = 0.5 * (1 - self.damage) * p.stiffness_N_m * kappa**2
        self.dissipated_energy = np.maximum(self.dissipated_energy, np.maximum(0, work - stored_at_maximum))
        self.stored_energy_J = float(np.sum(0.5 * (1 - self.damage) * p.stiffness_N_m * separation**2))
        return force

    @property
    def broken_count(self):
        return int(np.count_nonzero(self.damage == 1.0))
