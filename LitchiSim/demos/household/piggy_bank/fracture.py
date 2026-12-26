"""Instantaneous brittle branching on the loaded surface, in material coordinates.

A fracture episode is shorter than the rigid time step. Each cut is computed
on the current shell, costs surface energy and can feed more than one front.
No cuts, per-edge thresholds or candidate fragments are stored at reset.
"""

from dataclasses import dataclass

import numpy as np

from litchisim.engine.backend.custom.fracture_shell import (
    FractureShellMaterial,
    cohesive_damage,
)

from .vessel import DENSITY, FEATURES, MID, MM, WALL, Piece, components, unit


@dataclass
class Impact:
    point: np.ndarray
    inward: np.ndarray
    load: float
    work: float


class Clay:
    """A stationary disorder field in the ceramic, sampled at the crack tip."""

    def __init__(self, seed, strength):
        rng = np.random.default_rng(seed)
        self.waves = unit(rng.normal(size=(36, 3))) * rng.uniform(0.055, 0.22, (36, 1))
        self.phase = rng.uniform(0, 2 * np.pi, 36)
        self.modes = rng.normal(size=(36, 5)) * np.sqrt(2 / 36)
        self.material = FractureShellMaterial(
            thickness_m=WALL * MM,
            density_kg_m3=DENSITY,
            young_modulus_pa=34e9,
            poisson_ratio=0.22,
            cohesive_stiffness_pa_m=3.6e13 * strength,
            peak_traction_pa=13.5e6 * strength,
            fracture_energy_j_m2=6.4 * strength,
        )
        self.fresh_area = 0.0
        self.spent = 0.0
        self.budget = 0.0
        self.peak = 0.0
        self.events = []

    def field(self, x):
        return np.cos(x @ self.waves.T + self.phase) @ self.modes

    def resistance(self, x):
        return np.clip(1.0 + 0.18 * self.field(x)[..., 0], 0.58, 1.57)

    def response(self, hit):
        # Concentrated load on a thin wall. Estimate the local flexural
        # traction from F / h², using the same bilinear opening envelope as
        # the shared shell. Closing work is supplied by measured impulses.
        m = self.material
        opening = hit.load / (m.thickness_m**2 * m.cohesive_stiffness_pa_m)
        opening /= float(self.resistance(hit.point))
        damage = float(
            cohesive_damage(opening, m.elastic_opening_m, m.failure_opening_m)
        )
        self.peak = max(self.peak, damage)
        return damage

    def strike(self, body, hit, stamp):
        if self.response(hit) < 1.0 or hit.work <= 0:
            return [body]
        # Only part of dissipative compression work is available for creating
        # crack area. This accounting never supplies a separating impulse.
        budget = 0.37 * hit.work
        self.budget += budget
        return self.grow(body, hit.point, hit.inward, budget, stamp, 0)

    def grow(self, body, tip, axis, budget, stamp, level):
        m = self.material
        # Stop below the resolution of a thin-shell cross section.
        if (
            budget < m.fracture_energy_j_m2 * m.thickness_m**2
            or body.area < 80 * WALL**2
        ):
            return [body]
        n, point = self.direction(body, tip, axis, level)
        children, segments = divide(body, n, point, self.field)
        if len(children) < 2:
            return [body]
        length = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
        area = length * MM * m.thickness_m
        mid = segments.mean(1)
        cost = m.fracture_energy_j_m2 * (area @ self.resistance(mid))
        if cost > budget:
            return [body]
        self.fresh_area += area.sum()
        self.spent += cost
        self.events.append(
            [stamp, level, *tip, *n, length.sum(), cost, budget, len(segments)]
        )
        # Children receive only residual wave energy. A front can continue
        # from its new free edge, or arrest until the next real contact.
        weight = np.array(
            [c.area / (1.0 + np.linalg.norm(c.com - tip) / 65.0) for c in children]
        )
        result = []
        for child, portion in zip(children, weight / weight.sum(), strict=True):
            target = 0.72 * child.com + 0.28 * tip
            crack = mid[
                np.argmin(np.linalg.norm(mid - target, axis=1) * self.resistance(mid))
            ]
            child_axis = unit(0.54 * axis - 0.46 * unit(crack / MID))
            result.extend(
                self.grow(
                    child,
                    crack,
                    child_axis,
                    float(portion * (budget - cost)),
                    stamp,
                    level + 1,
                )
            )
        return result

    def direction(self, body, tip, axis, level):
        # Rank tensile directions transverse to the compression, with a
        # bending bias towards the long unsupported span. Local anisotropy
        # resolves nearly equal principal values under a centred blow.
        sample = self.field(tip)
        tangent = np.eye(3) - np.outer(axis, axis)
        cov = 0.5 * np.trace(body.inertia) * np.eye(3) - body.inertia
        fibre = unit(tangent @ sample[1:4])
        tension = tangent @ cov @ tangent / np.trace(cov) + 0.21 * np.outer(
            fibre, fibre
        )
        _, vec = np.linalg.eigh(tension)
        n = unit(vec[:, -1] + 0.33 * np.tanh(sample[4]) * axis)
        # Primary fracture nucleates in the loaded footprint. Further
        # fractures span the ligament between the front and the material COM.
        a = 0.06 if level == 0 else 0.78 + 0.11 * np.tanh(sample[0])
        return n, tip + a * (body.com - tip)


def divide(body, n, point, field):
    """Intersect polygon interiors with the zero set of a perturbed section."""
    faces = body.faces
    v = np.vstack(faces)
    signed = (v - point) @ n
    # Grain-scale deflection vanishes at the nucleation point. Interpolate
    # the field on each face, reusing the exact intersection on both sides.
    noise = field(v)[:, 4] - field(point)[4]
    d = signed + 3.7 * np.tanh(noise)
    d[np.abs(d) < 1.0e-7] = 1.0e-7
    sides = ([], [])
    cut = []
    idx = 0
    for f in faces:
        s = d[idx : idx + len(f)]
        idx += len(f)
        pos = s > 0
        if pos.all() or not pos.any():
            sides[int(pos[0])].append(f)
            continue
        left, right, edge = [], [], []
        for k, p in enumerate(f):
            if pos[k] != pos[k - 1]:
                t = s[k - 1] / (s[k - 1] - s[k])
                x = (1 - t) * f[k - 1] + t * p
                edge.append(x)
                left.append(x)
                right.append(x)
            (right if pos[k] else left).append(p)
        if len(edge) != 2:
            return [], None
        sides[0].append(np.array(left))
        sides[1].append(np.array(right))
        cut.append(edge)
    if not cut:
        return [], None
    groups = components(sides[0]) + components(sides[1])
    parts = [Piece(g) for g in groups]
    # A tiny grazing cut cannot be represented as a stable rigid shard.
    if min(c.area for c in parts) < 28.0 * WALL**2:
        return [], None
    for j in body.trim:
        anchor = unit(FEATURES[j][1] / MID) * MID

        def distance(c, anchor=anchor):
            return np.min(np.linalg.norm(c.vertices - anchor, axis=1))

        piece = min(parts, key=distance)
        piece.trim += (j,)
    return [Piece(p.faces, p.trim) if p.trim else p for p in parts], np.array(cut)
