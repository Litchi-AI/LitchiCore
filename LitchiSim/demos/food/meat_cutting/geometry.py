"""Conforming cohesive interfaces throughout the loin and matching knife collision geometry."""

from dataclasses import dataclass

import numpy as np
import trimesh


def boundary(tets):
    """Return outward faces shared by only one oriented tetrahedron."""
    faces = np.concatenate([
        tets[:, [1, 2, 3]], tets[:, [0, 3, 2]],
        tets[:, [0, 1, 3]], tets[:, [0, 2, 1]],
    ])
    _, inverse, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    return faces[counts[inverse] == 1]


@dataclass
class MeatMesh:
    points: np.ndarray
    tets: np.ndarray
    exterior: np.ndarray
    interface: np.ndarray
    face_bonds: np.ndarray
    pairs: np.ndarray
    bond_areas: np.ndarray
    section_size: int


def make_meat(spec, board_z):
    length, width, height = spec['size_m']
    nx, ny, nz = spec['cells']
    # The same stock supports every control. Slabs have separate, coincident
    # nodes on both sides of each internal section, each with its own tet mass.
    x_grid = np.linspace(-length / 2, length / 2, nx + 1)
    y, z = np.meshgrid(np.linspace(-1, 1, ny + 1), np.linspace(0, 1, nz + 1), indexing='ij')
    y, z = y.ravel(), z.ravel()
    ring = np.arange(len(y)).reshape(ny + 1, nz + 1)
    a, b, c, d = ring[:-1, :-1], ring[1:, :-1], ring[:-1, 1:], ring[1:, 1:]
    section = np.stack((a, b, d, a, d, c), axis=-1).reshape(-1, 3)
    section.sort(axis=1)
    points, tets = [], []
    for xs in zip(x_grid[:-1], x_grid[1:]):
        offset = len(points)
        for layer, x in enumerate(xs):
            s = x / (length / 2)
            shoulder = 1 - .12 * s**4
            section_y = y * width / 2 * shoulder * (1 - .15 * np.abs(2*z - 1)**5)
            section_y += .004 * np.sin(2.4 * s)
            top = height * (shoulder * (1 - .09*y**4) + .035*np.sin(2.8*y + 2*s))
            bottom = board_z + spec['particle_radius_m'] + .0015 * y**8
            points.extend(np.column_stack((np.full(len(y), x), section_y, bottom + z * top)))
            if layer == len(xs) - 1:
                continue
            a, b, c = (section + offset + layer * len(y)).T
            A, B, C = a + len(y), b + len(y), c + len(y)
            tets.extend(np.stack((a, b, c, C, a, b, B, C, a, A, B, C), axis=-1).reshape(-1, 4))

    points = np.asarray(points, dtype=np.float32)
    tets = np.asarray(tets, dtype=np.int32)
    flipped = determinants(points, tets) < 0
    tets[flipped, 1:3] = tets[flipped, 2:0:-1]
    surface = boundary(tets)
    # Slab i occupies rings 2*i and 2*i+1. The internal pairs and
    # quadrature areas are contiguous in (section, y, z) order.
    size = len(y)
    rings = np.arange(len(points), dtype=np.int32).reshape(2 * nx, size)
    pairs = np.stack((rings[1:-1:2], rings[2::2]), axis=-1).reshape(-1, 2)
    face_ring = surface // size
    internal = (np.ptp(face_ring, axis=1) == 0) & (face_ring[:, 0] > 0) & (face_ring[:, 0] < 2 * nx - 1)
    interface = surface[internal]
    face_bonds = ((interface // size - 1) // 2) * size + interface % size
    area = np.zeros(len(pairs))
    left = interface[:, 0] // size % 2 == 1
    area_per_corner = np.linalg.norm(face_normals(points[interface[left]]), axis=1) / 6
    np.add.at(area, face_bonds[left].ravel(), np.repeat(area_per_corner, 3))
    return MeatMesh(points, tets, surface[~internal], interface, face_bonds, pairs, area, size)


def determinants(points, tets):
    tetra = points[tets]
    return np.linalg.det(tetra[:, 1:] - tetra[:, :1])


def face_normals(triangles):
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


HANDLE_CENTER = np.array([0., -.148, .039])
HANDLE_RADIUS = .011
BLADE_HEEL = -.097
BLADE_EDGE_END = .087
BLADE_HALF_EDGE = .00006
BLADE_HALF_WIDTH = .00165
BLADE_BEVEL = .009


def knife_meshes():
    profile = [(BLADE_HEEL, 0), (BLADE_EDGE_END, 0), (.102, BLADE_BEVEL),
               (.121, .035), (.105, .049), (BLADE_HEEL, .053), (BLADE_HEEL, BLADE_BEVEL)]
    vertices = [(side * (BLADE_HALF_EDGE + (BLADE_HALF_WIDTH - BLADE_HALF_EDGE)
                         * min(z / BLADE_BEVEL, 1)), y, z)
                for y, z in profile for side in (-1, 1)]
    blade = trimesh.convex.convex_hull(vertices)
    handle = trimesh.creation.capsule(radius=HANDLE_RADIUS, height=.090, count=[16, 24])
    handle.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    handle.apply_translation(HANDLE_CENTER)
    rivets = []
    for y in (-.124, -.151, -.178):
        rivet = trimesh.creation.cylinder(radius=.0028, height=.0224, sections=20)
        rivet.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        rivet.apply_translation([0, y, .039])
        rivets.append(rivet)
    return blade, handle, trimesh.util.concatenate(rivets)


def board_mesh(size, top):
    half_x, half_y = np.asarray(size) / 2
    vertices = []
    for z, inset in ((top - .025, .0025), (top - .022, 0), (top - .0025, 0), (top, .0025)):
        radius = .019 - inset
        for i in range(4):
            direction = np.array(((1, 1), (-1, 1), (-1, -1), (1, -1))[i])
            centre = direction * (np.array([half_x, half_y]) - .019)
            angle = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 12)
            xy = centre + radius * np.column_stack((np.cos(angle), np.sin(angle)))
            vertices.extend(np.column_stack((xy, np.full(len(xy), z))))
    return trimesh.convex.convex_hull(vertices)
