"""Geometry admission for a pour replay that displays the nominal glass exterior."""
from __future__ import annotations

import math


def split_service(cfg: dict) -> bool:
    """Identify the two-receiver capture without importing the USD renderer."""
    return (
        cfg.get("motion", {}).get("hand", {}).get("grasp") == "body"
        and "second" in cfg.get("cups", {})
        and "thermal" not in cfg.get("sensors", {})
    )


def validate_glass_exterior(cfg: dict) -> None:
    """Reject numerical backing that enlarges the actual MPM cup mesh.

    The shared builder places backing behind the clearance-adjusted cavity.
    It must fit within both nominal radii and the physical bottom thickness.
    """
    collision = cfg['cups']['collision']
    names = ('radius_top', 'radius_bottom', 'inner_radius_top', 'inner_radius_bottom',
             'bottom_thickness', 'particle_clearance', 'sdf_backing_thickness')
    values = {name: float(collision.get(name, 0.)) for name in names}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError('OVRTX glass dimensions and backing must be finite')
    clearance, backing = values['particle_clearance'], values['sdf_backing_thickness']
    if min(clearance, backing) < 0:
        raise ValueError('OVRTX glass clearance and backing must be nonnegative')
    maximum = min(values['radius_top']-values['inner_radius_top']+clearance,
                  values['radius_bottom']-values['inner_radius_bottom']+clearance,
                  values['bottom_thickness']+clearance)
    if maximum < 0 or backing > maximum+1e-12:
        raise ValueError('OVRTX replay requires MPM backing within the nominal glass exterior: '
                         f'got {backing:g} m; maximum {maximum:g} m')


def validate_surface_centers(vertices, faces, points, *, rest_volume_m3):
    """Require valid closed outward geometry and query every recorded center.

    Center classification and distance are display observations. Normalized
    density isosurfaces need not enclose every input sample. Outside and exact
    ambiguous IDs remain reported; neither counts as an inside center. This
    contract never changes physical capture admission or native particle state.
    """
    import numpy as np
    from ._surface_winding import audit_mesh
    ids = np.arange(len(points), dtype=np.int32)
    audit = audit_mesh(vertices, faces, points, ids, rest_volume_m3=rest_volume_m3)
    if (not audit['geometry_valid'] or audit['invalid_native_query_ids']
            or audit['invalid_native_distance_ids']):
        raise ValueError('native particle display requires closed outward geometry and '
                         'valid finite nearest-surface queries for all recorded centers')
    return audit
