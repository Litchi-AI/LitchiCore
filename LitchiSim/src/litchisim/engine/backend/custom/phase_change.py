"""Conservative finite-volume enthalpy of a melting solid, in SI units.

The caller supplies boundary conductances (W/K) and reservoir temperatures.
There is no prescribed melt rate or shape trajectory. Fully melted cells leave
the solid; their latent enthalpy stays in the energy ledger. Liquid sensible
heat and transport belong to the caller's reservoir or fluid solver.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PhaseMaterial:
    density: float = 917.0
    conductivity: float = 2.2
    solid_heat_capacity: float = 2050.0
    liquid_heat_capacity: float = 4180.0
    latent_heat: float = 334000.0

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError("phase properties must be finite and positive SI values")

    def temperature(self, specific_enthalpy):
        h = np.asarray(specific_enthalpy, dtype=float)
        return np.minimum(h, 0) / self.solid_heat_capacity + np.maximum(
            h - self.latent_heat, 0) / self.liquid_heat_capacity

    def liquid_fraction(self, specific_enthalpy):
        return np.clip(np.asarray(specific_enthalpy) / self.latent_heat, 0, 1)


class EnthalpySolid:
    """A material-frame Cartesian solid, with local conduction and phase loss.

    ``occupied`` selects full cubic finite volumes of side ``spacing``. Heat
    exchange is pairwise conservative. Boundary fluxes are limited to the
    remaining sensible/latent capacity, with exactly that heat returned to the
    supplying reservoir. No material cell is activated after initialization.
    """

    def __init__(self, occupied, spacing, temperature=-18.0, material=None):
        self.material = material or PhaseMaterial()
        self.occupied = np.asarray(occupied, dtype=bool).copy()
        self.spacing = float(spacing)
        if (self.occupied.ndim != 3 or not self.occupied.any()
                or not np.isfinite(self.spacing) or self.spacing <= 0
                or not np.isfinite(temperature) or temperature > 0):
            raise ValueError("need a nonempty 3D solid, positive spacing and temperature <= 0 C")
        self.cell_mass = self.material.density * self.spacing**3
        self.enthalpy = np.where(self.occupied,
                                temperature*self.material.solid_heat_capacity,
                                self.material.latent_heat).astype(float)
        self.initial_mass = self.cell_mass * self.occupied.sum()
        self.initial_energy = self.energy
        self.external_energy = 0.0

    @property
    def fraction(self):
        return self.occupied * (1 - self.material.liquid_fraction(self.enthalpy))

    @property
    def temperature(self):
        return self.material.temperature(self.enthalpy)

    @property
    def mass(self):
        return float(self.fraction.sum()*self.cell_mass)

    @property
    def energy(self):
        return float(self.enthalpy[self.occupied].sum()*self.cell_mass)

    def exposed_faces(self):
        """Six boundary-face area arrays, ordered x-/x+/y-/y+/z-/z+."""
        f = self.fraction
        active = f > 1e-10
        out = []
        for axis in range(3):
            for sign in (-1, 1):
                neighbor = np.roll(active, -sign, axis=axis)
                edge = [slice(None)]*3
                edge[axis] = 0 if sign == -1 else -1
                neighbor[tuple(edge)] = False
                # A partially consumed boundary cell represents a receding
                # planar front: its face area remains dx^2 until the front
                # crosses it. Scaling area by the remaining volume would
                # create an artificial insulating layer at near-zero mass.
                out.append(active * ~neighbor * self.spacing**2)
        return np.asarray(out)

    def step(self, dt, boundaries):
        """Advance by dt; return joules drawn from each (conductance, C) pair."""
        dt = float(dt)
        p, dx = self.material, self.spacing
        stability = 6*p.conductivity*dt/(p.density*p.solid_heat_capacity*dx**2)
        if not np.isfinite(dt) or dt <= 0 or stability > 1:
            raise ValueError("unstable explicit solid conduction step")
        active = self.fraction > 1e-10
        temp = self.temperature
        delta = np.zeros_like(temp)
        # Each internal face is evaluated once and contributes equal/opposite J.
        for axis in range(3):
            a, b = [slice(None)]*3, [slice(None)]*3
            a[axis], b[axis] = slice(None, -1), slice(1, None)
            a, b = tuple(a), tuple(b)
            heat = dt*p.conductivity*dx*(temp[b]-temp[a])*(active[a] & active[b])
            delta[a] += heat
            delta[b] -= heat
        # Conduct internal heat explicitly, then solve the boundary fluxes at
        # the new cell temperature. In the solid, E = m*c*T; on the latent
        # plateau T = 0. This backward-Euler exchange cannot overshoot a cold
        # reservoir even when dt*G is larger than the cell heat capacity.
        cell_energy = self.enthalpy*self.cell_mass + delta
        cell_capacity = self.cell_mass*p.solid_heat_capacity
        denominator = np.full_like(temp, cell_capacity)
        numerator = cell_energy.copy()
        reservoirs = []
        for conductance, reservoir_temperature in boundaries:
            conductance = np.broadcast_to(np.asarray(conductance, float), temp.shape)
            if (not np.isfinite(conductance).all() or (conductance < 0).any()
                    or not np.isfinite(reservoir_temperature)):
                raise ValueError("boundary conductance must be nonnegative and finite")
            weight = dt*conductance*active
            denominator += weight
            numerator += weight*reservoir_temperature
            reservoirs.append((weight, reservoir_temperature))
        if reservoirs:
            boundary_temp = np.minimum(numerator/denominator, 0.)
            heat = [weight*(reservoir_temp-boundary_temp) for weight, reservoir_temp in reservoirs]
            net_heat = sum(heat)
            capacity = np.maximum(0., self.cell_mass*p.latent_heat-cell_energy)
            # Exchange with every reservoir stops when the cell fully melts.
            fraction = np.ones_like(temp)
            np.divide(capacity, net_heat, out=fraction, where=net_heat > capacity)
            delta += net_heat*fraction
            energies = np.array([(q*fraction).sum() for q in heat])
        else:
            energies = np.empty(0)
        self.enthalpy += delta/self.cell_mass
        self.external_energy += float(energies.sum())
        if self.enthalpy.max() > p.latent_heat+1e-5:
            raise RuntimeError("solid enthalpy exceeded the liquid-transfer boundary")
        return energies
