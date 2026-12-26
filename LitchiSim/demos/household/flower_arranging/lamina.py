"""Build passive bending chains from the same curved surfaces used in replay."""

import itertools

import numpy as np

from demos.industrial.insole_trimming.geometry import element as add
from litchisim.engine.backend.custom.beam import SupportedBeam

from .botany import organs

MM = 0.001
# thickness (mm), tissue density (g/mm³), modulus (MPa), effective depth
# of the curved section (mm RMS). Fold and midrib increase flexural rigidity.
TISSUE = {
    "petal": (0.14, 0.00086, 11.0, 0.39),
    "sepal": (0.25, 0.00077, 22.0, 0.38),
    "leaf": (0.21, 0.00081, 32.0, 0.29),
}
BLOOM = (16, 32, 64)
FOLIAGE = (128, 256, 512)
STEM = (1024, 2048, 4096)


def filters(i, family):
    # Whorls share clamped, overlapping roots. Keep their internal folds
    # out of self-contact while allowing the leaves to touch the flowers.
    bit = family[i]
    mask = 1 + sum(BLOOM + FOLIAGE + STEM)
    if family == BLOOM:
        mask -= BLOOM[i] + STEM[i]
    elif family == STEM:
        mask -= BLOOM[i]
    else:
        mask -= FOLIAGE[i]
    return {"contype": bit, "conaffinity": mask}


def rigidity(ds, width, kind):
    t, _, e, fold = TISSUE[kind]
    area = width * t * MM**2
    ei = e * 1.0e6 * area * (fold**2 + t * t / 12) * MM**2
    shear = 5 / 6 * e * 1.0e6 * area / 2.68
    beam = SupportedBeam(
        [0, ds, 2 * ds], (0, 2), bending_rigidity_nm2=ei, shear_rigidity_n=shear
    )
    mid = beam.solve([0, 0.001, 0]).deflection_m[1]
    return 0.001 * ds * ds / (4 * mid)


def area_mm2(p):
    d = p[1:, 1:] - p[:-1, :-1]
    e = p[1:, :-1] - p[:-1, 1:]
    return 0.5 * np.linalg.norm(np.cross(d, e), axis=2).sum()


def hull(asset, body, key, grid, pivot, mass, i, thickness):
    # Narrow convex pieces follow the curvature instead of closing the cup.
    rows, cols = grid.shape[:2]
    p = (
        grid
        if rows <= 7
        else grid[
            np.ix_(
                np.unique(np.r_[0:rows:2, rows - 1]),
                np.unique(np.r_[0:cols:2, cols - 1]),
            )
        ]
    )
    tangent, across = np.gradient(p, axis=(0, 1))
    n = np.cross(tangent, across)
    n *= 0.5 * thickness / np.maximum(1.0e-9, np.linalg.norm(n, axis=2, keepdims=True))
    vertices = (np.concatenate((p + n, p - n), axis=0) - pivot) * MM
    add(asset, "mesh", name=key, vertex=vertices, inertia="convex")
    add(
        body,
        "geom",
        name=key,
        type="mesh",
        mesh=key,
        mass=mass * 0.001,
        margin=0,
        condim=3,
        solref=[0.00155, 1.0],
        solimp=[0.92, 0.99, 0.00028],
        friction=[0.38, 0.00003, 0.00001],
        **filters(i, FOLIAGE if key.startswith("leaf") else BLOOM),
    )


def attach(asset, stem, i, ds, scale):
    total = 0.0
    for blade in organs(i, ds):
        kind = blade.kind
        t, density, _, _ = TISSUE[kind]
        b = stem[blade.section]
        if blade.branch is not None:
            for j, (a, c) in enumerate(itertools.pairwise(blade.branch)):
                mass = np.pi * 0.9**2 * np.linalg.norm(c - a) * 0.00079
                add(
                    b,
                    "geom",
                    name=f"petiole{i}_{blade.name}_{j}",
                    type="capsule",
                    fromto=np.r_[a, c] * MM,
                    size=[0.0009],
                    mass=mass * MM,
                    margin=0,
                    **filters(i, FOLIAGE),
                )
                total += mass
        centres = blade.centres
        prev = np.zeros(3)
        for j, (a, c) in enumerate(itertools.pairwise(blade.rows)):
            key = f"{blade.name}_{j}"
            pivot = centres[j]
            b = add(b, "body", name=key, pos=(pivot - prev) * MM)
            prev = pivot
            section = blade.grid[a : c + 1]
            row = section[len(section) // 2]
            axis = row[-1] - row[0]
            axis = axis / np.linalg.norm(axis)
            length = np.linalg.norm(centres[j + 1] - pivot) * MM
            area = area_mm2(section)
            mass = area * t * density
            k = scale * rigidity(length, area / (length / MM), kind)
            inertia = mass * MM * length**2 / 3
            add(
                b,
                "joint",
                name=key,
                type="hinge",
                axis=axis,
                armature=0,
                stiffness=k,
                damping=0.72 * (blade.count - j) ** 1.2 * np.sqrt(k * inertia),
                limited="true",
                range=[-0.98, 0.98],
                solreflimit=[0.0016, 1],
            )
            # Subdivide highly curved free edges. A single convex hull
            # would span the hollow under a curled lip.
            rows = [0, len(section) - 1]
            count = 3 if kind == "petal" else 2
            if j == blade.count - 1:
                if kind == "leaf":
                    rows = [0, 7, 12]
                    count = 4
                if kind == "petal" and np.linalg.norm(row[-1] - row[0]) > 30:
                    rows = [0, 4, 6, 7]
                    count = 6
            cuts = np.linspace(0, section.shape[1] - 1, count + 1, dtype=int)
            for top, bottom in itertools.pairwise(rows):
                for m, (left, right) in enumerate(itertools.pairwise(cuts)):
                    strip = section[top : bottom + 1, left : right + 1]
                    hull(
                        asset,
                        b,
                        f"{key}_{top}_{m}",
                        strip,
                        pivot,
                        mass * area_mm2(strip) / area,
                        i,
                        t,
                    )
            total += mass
    return total
