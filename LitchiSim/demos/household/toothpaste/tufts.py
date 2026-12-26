"""Force-driven short beams under a deforming envelope of toothbrush tips."""

import numpy as np
from scipy.spatial import Delaunay

from litchisim.engine.backend.custom.beam import SupportedBeam

DIAMETER = 0.00013
FILAMENTS = 38
LENGTH = 0.0115
SPLAY = np.deg2rad(18.0)
YOUNG = 1.25e9


def sockets():
    return [
        (j, i, x, y)
        for j, x in enumerate(np.linspace(-12.65, 12.65, 12))
        for i, y in enumerate(np.linspace(-4.71, 4.71, 5))
        if not (j in (0, 11) and i in (0, 4))
    ]


def recess(j, i):
    return 0.45 if i in (0, 4) and j % 3 != 1 else 0.0


def modes(young):
    """As in bead sweeping, a symmetric half-beam gives a clamped tip mode."""
    r = DIAMETER / 2
    area = FILAMENTS * np.pi * r * r
    span = np.linspace(-LENGTH, LENGTH, 25)
    beam = SupportedBeam(
        span,
        (0, 24),
        bending_rigidity_nm2=young * area * r * r / 4,
        shear_rigidity_n=(5 / 6) * young * area / (2 * 1.38),
    )
    response = beam.point_load_response(np.zeros(25), 12)
    k = 0.5 / response.compliance
    mode = 1 - response.unit.deflection_m[12:] / response.compliance
    # Average the transverse compliance for a ring of splayed fibres.
    vertical = np.sin(SPLAY) ** 2
    lateral = 1 - 0.5 * vertical
    stiffness = k / np.array([lateral, lateral, vertical])
    mass = 1150 * area * LENGTH * np.trapezoid(mode**2, dx=1 / 12)
    return mode, stiffness, mass


def envelope():
    """A single outer surface interpolates the independently moving tufts.

    A sub-cell air gap between neighbouring fibres cannot be resolved by
    MPM. The 56 tip centres are the degrees of freedom, including on the rim.
    """
    top = []
    ids = []
    for k, (j, i, x, y) in enumerate(sockets()):
        z = -0.08 - recess(j, i)
        top.append((x, y, z))
        ids.append(k)
        if i in (0, 4):
            top.append((x, np.sign(y) * 5.82, z))
            ids.append(k)
        if j in (0, 11):
            top.append((np.sign(x) * 13.75, y, z))
            ids.append(k)
    top = np.array(top)
    tri = Delaunay(top[:, :2])
    n = len(top)
    # A root, a half-length station, and the deforming tips.
    vertices = (
        np.vstack(
            [top, top * [1, 1, 0.5] - [0, 0, 5.75], top * [1, 1, 0] - [0, 0, 11.5]]
        )
        * 0.001
    )
    sides = []
    for t, adj in zip(tri.simplices, tri.neighbors, strict=True):
        for d in np.flatnonzero(adj < 0):
            for off in [0, n]:
                a, b = t[(d + 1) % 3] + off, t[(d + 2) % 3] + off
                sides.extend([[a, a + n, b + n], [a, b + n, b]])
    faces = np.vstack([tri.simplices, tri.simplices[:, ::-1] + 2 * n, sides])
    return vertices, faces, np.tile(ids, 3), np.repeat([1.0, 0.5, 0.0], n)
