from __future__ import annotations

from typing import Any


def resolve_zip_tie_physics_config(cfg: dict) -> dict[str, Any]:
    pcfg = dict(cfg.get("physics", {}) or {})
    zcfg = cfg.get("zip_tie", {}) or {}
    material = str(zcfg.get("material", "")).lower()
    if material not in {"pa66_nylon", "nylon_6_6", "pa66"}:
        return pcfg

    width = max(1.0e-6, float(zcfg.get("strap_width", 0.0046)))
    thickness = max(1.0e-6, float(zcfg.get("strap_thickness", 0.0011)))
    density = float(zcfg.get("density_kg_m3", 1140.0))
    young = float(zcfg.get("young_modulus_pa", 3.2e9))
    poisson = float(zcfg.get("poisson_ratio", 0.38))
    shear = young / (2.0 * (1.0 + poisson))
    yield_strain = float(zcfg.get("yield_strain", 0.035))

    area = width * thickness
    inertia_easy = width * thickness**3 / 12.0
    inertia_hard = thickness * width**3 / 12.0
    torsion_constant = width * thickness**3 * max(
        0.0,
        1.0 / 3.0 - 0.21 * thickness / width * (1.0 - thickness**4 / (12.0 * width**4)),
    )
    anisotropy = inertia_hard / max(inertia_easy, 1.0e-18)
    yield_curvature = 2.0 * yield_strain / thickness

    pcfg["zip_material_density_kg_m3"] = density
    pcfg["zip_material_young_modulus_pa"] = young
    pcfg["zip_material_shear_modulus_pa"] = shear
    pcfg["zip_material_area_m2"] = area
    pcfg["zip_material_bend_easy_ei"] = young * inertia_easy
    pcfg["zip_material_bend_hard_ei"] = young * inertia_hard
    pcfg["zip_material_twist_gj"] = shear * torsion_constant
    pcfg["zip_flat_strap_anisotropy"] = anisotropy
    pcfg["zip_flat_strap_derived_yield_curvature"] = yield_curvature

    if bool(pcfg.get("zip_material_apply_pa66_preset", True)):
        pcfg["zip_flat_strap_plastic_yield_curvature"] = float(
            pcfg.get("zip_flat_strap_plastic_yield_curvature", yield_curvature)
        )
        pcfg["zip_flat_strap_plastic_max_curvature"] = float(
            pcfg.get("zip_flat_strap_plastic_max_curvature", 2.2 * yield_curvature)
        )
        pcfg["zip_contact_friction"] = float(pcfg.get("zip_contact_friction", zcfg.get("surface_friction", 0.34)))
    return pcfg
