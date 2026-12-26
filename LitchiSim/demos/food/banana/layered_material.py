"""Provisional spatial material field for a two-layer banana peel shell.

These numbers define a demonstrator, not measurements of the target fruit.
Longitudinal ``s`` runs from the attached root (0) to the pulled tab (1).
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class LayeredPeelField:
    thickness_m: np.ndarray
    area_density_kg_m2: np.ndarray
    membrane_long_N_m: np.ndarray
    membrane_cross_N_m: np.ndarray
    bending_long_N_m: np.ndarray
    bending_cross_N_m: np.ndarray


@dataclass(frozen=True)
class LayeredPeelProfile:
    """Two bonded layers with a linear root-to-tab thickness profile."""

    root_thickness_m: float = .0025
    tab_thickness_m: float = .0015
    outer_fraction: float = .25
    outer_density_kg_m3: float = 1100.
    inner_density_kg_m3: float = 950.
    outer_E_long_Pa: float = 500_000.
    outer_E_cross_Pa: float = 200_000.
    inner_E_long_Pa: float = 40_000.
    inner_E_cross_Pa: float = 20_000.

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{field.name} must be finite and positive")
        if self.outer_fraction >= 1:
            raise ValueError("outer_fraction must lie between zero and one")
        if self.outer_E_long_Pa <= self.inner_E_long_Pa:
            raise ValueError("outer longitudinal layer should be the backbone")
        if self.outer_E_cross_Pa <= self.inner_E_cross_Pa:
            raise ValueError("outer transverse layer should be the backbone")

    def evaluate(self, s: np.ndarray) -> LayeredPeelField:
        s = np.asarray(s, dtype=np.float64)
        if not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
            raise ValueError("material coordinate s must be finite and in [0, 1]")
        thickness = (1-s)*self.root_thickness_m+s*self.tab_thickness_m
        inner_t = (1-self.outer_fraction)*thickness
        outer_t = self.outer_fraction*thickness
        mass = self.inner_density_kg_m3*inner_t+self.outer_density_kg_m3*outer_t

        def directional_response(inner_E: float, outer_E: float) -> tuple[np.ndarray, np.ndarray]:
            inner_A = inner_E*inner_t
            outer_A = outer_E*outer_t
            A = inner_A+outer_A
            inner_z = inner_t/2
            outer_z = inner_t+outer_t/2
            neutral_z = (inner_A*inner_z+outer_A*outer_z)/A
            D = (inner_E*(inner_t**3/12+inner_t*(inner_z-neutral_z)**2)
                 + outer_E*(outer_t**3/12+outer_t*(outer_z-neutral_z)**2))
            return A, D

        A_long, D_long = directional_response(self.inner_E_long_Pa, self.outer_E_long_Pa)
        A_cross, D_cross = directional_response(self.inner_E_cross_Pa, self.outer_E_cross_Pa)
        return LayeredPeelField(thickness, mass, A_long, A_cross, D_long, D_cross)
