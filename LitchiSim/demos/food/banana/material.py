"""Provisional SI shell parameters and explicit directional edge response."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np

from litchisim.engine.backend.newton_deformable_surface import DeformableSurfaceMaterial


@dataclass(frozen=True)
class BananaParams:
    provenance: str = "provisional; no target-fruit peel measurements"
    # A ripe-peel starting point: 2 mm at a provisional bulk density of
    # 1000 kg/m³. The sheet mass and its rendered thickness use the same value.
    peel_thickness_m: float = 0.002
    area_density_kg_m2: float = 2.0
    newton_stretch_stiffness: float = 10.0
    newton_area_stiffness: float = 10.0
    newton_triangle_damping: float = 0.0001
    newton_bending_stiffness: float = 1e-5
    newton_bending_damping: float = 1e-4
    pregrasp_pose_support_N_m: float = 2.0
    pose_support_release_s: float = 0.3
    anchor_relative_damping_s: float = 20.0
    fiber_longitudinal_N_m: float = 0.0005
    fiber_transverse_N_m: float = 0.00015
    fiber_damping_N_s_m: float = 0.0000003
    max_edge_stretch_ratio: float = 1.2
    strain_projection_iterations: int = 20
    contact_radius_m: float = 0.001
    contact_stiffness: float = 50000.0
    contact_damping: float = 100.0
    contact_friction: float = 0.55
    cohesive_stiffness_Pa_m: float = 750000.0
    cohesive_peak_Pa: float = 750.0
    cohesive_energy_J_m2: float = 4.0
    cohesive_tangent_weight: float = 0.5
    grip_stiffness_N_m: float = 50.0
    grip_damping_N_s_m: float = 0.08
    grip_force_cap_N: float = 3.0
    thumb_drag_force_cap_N: float = 3.0
    grip_friction: float = 0.6
    grip_capture_gap_m: float = 0.005
    grip_release_gap_m: float = 0.015
    grip_patch_radius_m: float = 0.005
    grip_reach_ratio: float = 1.05
    grip_slip_velocity_retention: float = 0.1

    def __post_init__(self):
        numeric = [v for k, v in asdict(self).items() if k != "provenance"]
        if not all(np.isfinite(numeric)) or any(v <= 0 for v in numeric):
            raise ValueError("banana SI parameters must be finite and positive")
        if self.fiber_longitudinal_N_m <= self.fiber_transverse_N_m:
            raise ValueError("longitudinal peel fibers must be stiffer than transverse fibers")
        if 2*self.cohesive_energy_J_m2/self.cohesive_peak_Pa <= self.cohesive_peak_Pa/self.cohesive_stiffness_Pa_m:
            raise ValueError("cohesive failure separation must exceed peak separation")
        if self.grip_release_gap_m <= self.grip_capture_gap_m:
            raise ValueError("grip release gap must exceed capture gap")
        if self.grip_reach_ratio <= 1 or self.grip_slip_velocity_retention >= 1:
            raise ValueError("grip slip requires reach ratio above one and velocity retention below one")
        if self.max_edge_stretch_ratio <= 1 or self.strain_projection_iterations < 1:
            raise ValueError("edge strain projection requires a ratio above one and iterations")

    def newton_material(self) -> DeformableSurfaceMaterial:
        return DeformableSurfaceMaterial(
            area_density_kg_m2=self.area_density_kg_m2,
            stretch_stiffness=self.newton_stretch_stiffness,
            area_stiffness=self.newton_area_stiffness,
            triangle_damping=self.newton_triangle_damping,
            bending_stiffness=self.newton_bending_stiffness,
            bending_damping=self.newton_bending_damping,
            particle_radius_m=self.contact_radius_m,
            contact_stiffness=self.contact_stiffness,
            contact_damping=self.contact_damping,
            friction=self.contact_friction,
            anchor_relative_damping_s=self.anchor_relative_damping_s,
        )


from litchisim.engine.backend.custom.fibers import (
    FiberNetwork, fiber_forces, validate_explicit_fiber_stability,
)
