"""Procedural SI-unit glassware; flask openings have actual inner walls."""
from __future__ import annotations

import math
import numpy as np
import trimesh


FLASK_PROFILE = np.asarray([
    [0., .022], [.004, .026], [.012, .029], [.055, .011],
    [.063, .009], [.093, .009], [.095, .010],
])


def bore_profile(cfg):
    return np.array([[0., cfg['tip_inner_radius_m']],
                     [.012, cfg['tip_inner_radius_m']],
                     [.025, cfg['bore_radius_m']],
                     [cfg['tube_length_m'], cfg['bore_radius_m']]])


def profile_volume(height, profile):
    volume = 0.
    for (a, ra), (b, rb) in zip(profile[:-1], profile[1:]):
        if height <= a:
            break
        h = min(height, b) - a
        r = ra + (rb - ra) * h / (b - a)
        volume += math.pi * h * (ra**2 + ra * r + r**2) / 3
    return volume


def column_height(volume, cfg):
    profile = bore_profile(cfg)
    lower, upper = 0., cfg['tube_length_m']
    for _ in range(35):
        middle = (lower + upper) / 2
        if profile_volume(middle, profile) < volume:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def revolve(profile, segments=96):
    """Revolve a closed radius/height cross-section, retaining the cavity."""
    profile = np.asarray(profile, dtype=float)
    angles = np.arange(segments) * 2 * math.pi / segments
    vertices = np.stack([np.column_stack((r * np.cos(angles), r * np.sin(angles),
                                          np.full(segments, z))) for z, r in profile])
    faces = []
    for ring in range(len(profile) - 1):
        for i in range(segments):
            a, b = ring * segments + i, ring * segments + (i + 1) % segments
            faces.extend(((a, b, b + segments), (a, b + segments, a + segments)))
    mesh = trimesh.Trimesh(vertices.reshape(-1, 3), np.asarray(faces), process=False)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def flask_mesh():
    outer = FLASK_PROFILE.copy()
    outer[:, 1] += .0012
    outer[0, 0] -= .0012
    # Walk the inner surface downward: a flat base closes the glass thickness,
    # while the annular rim joins two walls and leaves the neck open.
    return revolve(np.vstack(([[-.0012, 0.]], outer, FLASK_PROFILE[::-1],
                               [[0., 0.], [-.0012, 0.]])))


def reservoir_volume(height):
    height = float(np.clip(height, 0, FLASK_PROFILE[-1, 0]))
    return profile_volume(height, FLASK_PROFILE)


def reservoir_height(volume):
    if not math.isfinite(volume) or volume < 0 or volume > reservoir_volume(FLASK_PROFILE[-1, 0]):
        raise ValueError('reservoir volume is outside flask capacity')
    lo, hi = 0., float(FLASK_PROFILE[-1, 0])
    for _ in range(45):
        mid = (lo + hi) / 2
        if reservoir_volume(mid) < volume:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def reservoir_mesh(volume):
    height = max(reservoir_height(volume), .00001)
    profile = FLASK_PROFILE[FLASK_PROFILE[:, 0] < height].copy()
    profile[:, 1] = np.maximum(profile[:, 1] - .0001, .00001)
    radius = np.interp(height, FLASK_PROFILE[:, 0], FLASK_PROFILE[:, 1]) - .0001
    return revolve(np.vstack(([[0., 0.]], profile, [[height, radius], [height, 0.]])))


def tube_mesh(cfg):
    inner = bore_profile(cfg)
    outer = inner.copy()
    outer[:, 1] += .0008
    return revolve(np.vstack((outer, inner[::-1], outer[:1])), 48)


def bulb_mesh(compression, cfg):
    mesh = trimesh.creation.icosphere(subdivisions=3)
    # Reduced-order elastomer volume controlled by measured finger closure.
    # The squeeze axis is +X; axial/radial shape preserves the gas volume used
    # by the hydraulic model, rather than independently animating a skin.
    ratio = 1 - cfg['maximum_bulb_compression'] * compression
    radii = np.array([.009 * ratio, .009, .016])
    target = cfg['bulb_volume_m3'] * ratio
    radii *= (target / (mesh.volume * np.prod(radii)))**(1 / 3)
    mesh.vertices *= radii
    angle = cfg.get('squeeze_angle_rad', 0.)
    rotation = trimesh.transformations.rotation_matrix(angle, [0., 0., 1.])
    mesh.apply_transform(rotation)
    mesh.vertices[:, 2] += cfg['tube_length_m'] + .012
    return mesh


def column_mesh(volume, cfg):
    height = max(column_height(volume, cfg), .00001)
    bore = bore_profile(cfg)
    profile = bore[bore[:, 0] < height].copy()
    radius = np.interp(height, bore[:, 0], bore[:, 1])
    return revolve(np.vstack(([[0., 0.]], profile, [[height, radius], [height, 0.]])), 48)


def box(size, center):
    mesh = trimesh.creation.box(extents=size)
    mesh.apply_translation(center)
    return mesh
