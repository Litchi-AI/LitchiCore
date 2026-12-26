"""Translate laboratory glass geometry and material data to shared SI parameters."""

import numpy as np
from litchisim.engine.backend.custom.hydraulics import (
    CapillaryHydraulics,
    CapillaryParameters,
    positive,
)

from .geometry import bore_profile, profile_volume


class DropperHydraulics(CapillaryHydraulics):
    """Translate laboratory glass geometry/config into shared SI parameters."""

    def __init__(self, cfg):
        length = positive(cfg["tube_length_m"], "tube length")
        self.bore = positive(cfg["bore_radius_m"], "bore radius")
        profile = bore_profile(cfg)
        heights = np.linspace(0.0, length, 2049)
        volumes = np.array([profile_volume(h, profile) for h in heights])
        super().__init__(
            CapillaryParameters(
                density_kg_m3=cfg["density_kg_m3"],
                viscosity_pa_s=cfg["viscosity_pa_s"],
                surface_tension_n_m=cfg["surface_tension_n_m"],
                tip_radius_m=cfg["tip_inner_radius_m"],
                tip_length_m=cfg["tip_length_m"],
                bulb_volume_m3=cfg["bulb_volume_m3"],
                maximum_compression=cfg["maximum_bulb_compression"],
            ),
            column_heights_m=heights,
            column_volumes_m3=volumes,
        )
