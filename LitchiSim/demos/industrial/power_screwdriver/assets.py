"""Fixed workholding and the physical profiles of the hand flat driver and slotted screw."""

from pathlib import Path

import numpy as np
import trimesh

# Body-local dimensions shared by contact geometry and visual meshes.
BLADE_HALF_WIDTH = 0.008
BLADE_HALF_THICKNESS = 0.00125
SLOT_HALF_WIDTH = 0.00136
SHOULDER_Z = 0.01255
HEAD_RADIUS = 0.015
FLOOR_Z = SHOULDER_Z + 0.006
TOP_Z = FLOOR_Z + 0.0046
TIP_Z = FLOOR_Z - 0.11930
LAND = 0.006
GRIP_RADIUS = 0.015
GRIP_LOW, GRIP_HIGH = 0.032, 0.076


def prepare_nut(cfg):
    """Keep the collision segments in the original nut's OBJ reference frame."""
    asset_dir = Path(cfg["assets"]["cache_dir"])
    for i, angle in enumerate(np.arange(8) * np.pi / 4):
        path = asset_dir / f"nut_collision_v5_{i}.obj"
        if path.is_file():
            continue
        segment = trimesh.creation.box(extents=(0.008, 0.012, 0.030))
        transform = trimesh.transformations.rotation_matrix(angle, (0.0, 0.0, 1.0))
        transform[:3, 3] = (0.0165 * np.cos(angle), 0.0165 * np.sin(angle), 0.021)
        segment.apply_transform(transform)
        segment.export(path)


def cheek_vertices(side):
    """Cylindrical segment with a planar slot flank and a beveled outer edge."""
    sections = []
    for z, r in (
        (FLOOR_Z, HEAD_RADIUS),
        (TOP_Z - 0.0006, HEAD_RADIUS),
        (TOP_Z, HEAD_RADIUS - 0.0006),
    ):
        # A light edge break at the slot entrance.
        t0 = np.arcsin((SLOT_HALF_WIDTH + (0.00028 if z == TOP_Z else 0.0)) / r)
        theta = np.linspace(t0, np.pi - t0, 65)
        sections.append(
            np.column_stack(
                (r * np.cos(theta), side * r * np.sin(theta), np.full(theta.shape, z))
            )
        )
    return np.vstack(sections)


def slotted_screw(source):
    """Retain the M20 shank below the bearing face, replace the whole cap."""
    raw = trimesh.load(source, force="mesh", process=False)
    pts = np.asarray(raw.vertices).copy()
    pts[:, 1:] *= -1
    pts[:, 2] += SHOULDER_Z + 0.020
    keep = (pts[raw.faces, 2] <= SHOULDER_Z + 1e-8).all(axis=1)
    body = trimesh.Trimesh(pts, raw.faces[keep], process=False)
    body.remove_unreferenced_vertices()
    parts = [body]
    band = trimesh.creation.cylinder(
        radius=HEAD_RADIUS, height=FLOOR_Z - SHOULDER_Z, sections=144
    )
    band.apply_translation((0, 0, (SHOULDER_Z + FLOOR_Z) / 2))
    parts.append(trimesh.graph.smooth_shade(band, angle=np.deg2rad(25)))
    for side in (-1, 1):
        cap = trimesh.Trimesh(vertices=cheek_vertices(side), process=False).convex_hull
        parts.append(trimesh.graph.smooth_shade(cap, angle=np.deg2rad(25)))
    return trimesh.util.concatenate(parts)


def blade_transition():
    """Forged taper from the flat tip to the circular steel shaft."""
    z0 = TIP_Z + LAND
    points = [
        [x * BLADE_HALF_WIDTH, y * BLADE_HALF_THICKNESS, z0]
        for x in [-1, 1]
        for y in [-1, 1]
    ]
    points.extend(
        [
            [0.0045 * np.cos(a), 0.0045 * np.sin(a), z0 + 0.019]
            for a in np.linspace(0, 2 * np.pi, 32, endpoint=False)
        ]
    )
    return np.array(points)


def driver_parts():
    """Yield meshes in the free tool's body frame. All parts share one pose."""
    steel = (0.65, 0.68, 0.72, 1)
    rubber = (0.045, 0.071, 0.082, 1)
    amber = (0.92, 0.245, 0.026, 1)
    slate = (0.135, 0.18, 0.19, 1)
    tip = trimesh.creation.box(
        extents=(2 * BLADE_HALF_WIDTH, 2 * BLADE_HALF_THICKNESS, LAND)
    )
    tip.apply_translation((0, 0, TIP_Z + LAND / 2))
    tip.unmerge_vertices()
    yield "screwdriver_bit", tip, steel
    taper = trimesh.Trimesh(vertices=blade_transition(), process=False).convex_hull
    taper.unmerge_vertices()
    yield "screwdriver_taper", taper, steel
    begin = TIP_Z + LAND + 0.019
    shaft = trimesh.creation.cylinder(radius=0.0045, height=-0.003 - begin, sections=64)
    shaft.apply_translation((0, 0, (begin - 0.003) / 2))
    yield (
        "screwdriver_shaft",
        trimesh.graph.smooth_shade(shaft, angle=np.deg2rad(25)),
        steel,
    )

    def turned(*profile):
        return trimesh.creation.revolve(np.asarray(profile), sections=96)

    r, lo, hi = GRIP_RADIUS, GRIP_LOW, GRIP_HIGH
    yield (
        "screwdriver_handle",
        turned(
            (0.0, lo),
            (r - 0.0007, lo),
            (r, lo + 0.0007),
            (r, hi - 0.0008),
            (r - 0.0008, hi),
            (0.0, hi),
        ),
        rubber,
    )
    yield (
        "driver_neck",
        turned(
            (0.0, -0.005),
            (0.009, -0.005),
            (0.010, -0.0035),
            (0.010, 0.004),
            (0.011, 0.006),
            (0.0106, 0.020),
            (0.012, 0.027),
            (0.0142, 0.030),
            (0.0142, lo),
            (0.0, lo),
        ),
        slate,
    )
    yield (
        "driver_collar",
        turned(
            (0.009, 0.005),
            (0.011, 0.005),
            (0.0114, 0.006),
            (0.0114, 0.009),
            (0.011, 0.010),
            (0.009, 0.010),
            (0.009, 0.005),
        ),
        amber,
    )
    for name, z in (("base", lo + 0.002), ("top", hi - 0.003)):
        yield (
            "band_" + name,
            turned(
                (r, z),
                (r + 0.00004, z),
                (r + 0.00004, z + 0.001),
                (r, z + 0.001),
                (r, z),
            ),
            amber,
        )
    # Longitudinal grip inlays make both winding and release visible.
    for k in range(8):
        theta = k * np.pi / 4
        accent = k in (0, 4)
        width = 0.0016 if accent else 0.0011
        mesh = trimesh.creation.box(extents=[0.0003, width, 0.032])
        mesh.unmerge_vertices()
        mesh.apply_translation([r - 0.0001, 0.0, (lo + hi) / 2])
        mesh.apply_transform(trimesh.transformations.rotation_matrix(theta, [0, 0, 1]))
        yield f"inlay_{k}", mesh, amber if accent else slate
    mark = trimesh.creation.box(extents=[0.0003, 0.0024, 0.011])
    mark.unmerge_vertices()
    mark.apply_translation([0.0109, 0.0, 0.0158])
    yield "driver_index", mark, amber
