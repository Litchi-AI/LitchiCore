"""Noncontact surroundings, grouped by finish. All dimensions in metres."""

from collections import defaultdict

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from litchisim.engine.frontend import HeadlessFrontend

ALLOY = (0.54, 0.61, 0.64)
INK = (0.044, 0.078, 0.102)
SEA = (0.047, 0.275, 0.28)
MILK = (0.87, 0.86, 0.78)
SUN = (0.94, 0.49, 0.075)
PEARL = (0.72, 0.79, 0.80)
WALNUT = (0.386, 0.211, 0.111)
OAK = (0.62, 0.418, 0.246)
RED = (0.76, 0.196, 0.073)


class Furnishings:
    def __init__(self):
        self.parts = defaultdict(list)

    def add(self, shape, p, color, angles=None):
        if angles is not None:
            shape.apply_transform(
                trimesh.transformations.euler_matrix(*np.deg2rad(angles))
            )
        shape.apply_translation(p)
        self.parts[tuple(color)].append(shape)

    def box(self, p, size, color, angles=None):
        self.add(trimesh.creation.box(extents=size), p, color, angles)

    def disk(self, p, r, h, color, angles=None, n=32):
        self.add(
            trimesh.creation.cylinder(radius=r, height=h, sections=n), p, color, angles
        )

    def oval(self, p, size, color, angles=None):
        self.add(
            trimesh.creation.icosphere(subdivisions=2).apply_scale(size),
            p,
            color,
            angles,
        )

    def stem(self, a, b, r, color):
        self.add(
            trimesh.creation.cylinder(radius=r, segment=[a, b], sections=10),
            [0, 0, 0],
            color,
        )

    def register(self, frontend):
        self.names = []
        for i, (color, parts) in enumerate(self.parts.items()):
            name = f"surroundings_{i:03d}"
            m = trimesh.util.concatenate(parts)
            m.unmerge_vertices()
            frontend.add_mesh(
                name,
                m.vertices,
                m.faces,
                color=color,
                solid=True,
                normals=m.vertex_normals,
            )
            self.names.append(name)

    def snapshot(self, frontend):
        for name in self.names:
            frontend.update_pose(name, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))


def surround(setup, build):
    register, snapshot = setup.register, setup.snapshot
    furniture = Furnishings()

    def add(frontend):
        register(frontend)
        if not isinstance(frontend, HeadlessFrontend):
            build(furniture)
            furniture.register(frontend)

    def update(frontend, time):
        snapshot(frontend, time)
        if not isinstance(frontend, HeadlessFrontend):
            furniture.snapshot(frontend)

    setup.register, setup.snapshot = add, update
    return setup


def casework(s, y, top, wood=False):
    """Wall, recessed backs, adjustable shelves and handles."""
    wall = (0.59, 0.69, 0.705) if not wood else (0.69, 0.69, 0.56)
    body = (0.215, 0.375, 0.405) if not wood else (0.303, 0.425, 0.348)
    s.box([0, y + 0.17, 0.38], [7, 0.045, 3.6], wall)
    s.box([0, 0, -0.83], [7, 6, 0.045], (0.26, 0.285, 0.27))
    for z in [top, top + 0.405]:
        s.box([0, y + 0.02, z], [6, 0.255, 0.02], WALNUT if wood else INK)
        s.box([0, y - 0.11, z], [6, 0.01, 0.014], OAK if wood else ALLOY)
    for i in range(-5, 6):
        x = i * 0.495
        s.box([x, y + 0.133, top + 0.205], [0.489, 0.015, 0.377], body)
        s.box(
            [x - 0.245, y + 0.012, top + 0.216],
            [0.011, 0.254, 0.405],
            MILK if wood else PEARL,
        )
        s.box([x, y - 0.11, top + 0.73], [0.486, 0.037, 0.638], body)
        s.box([x, y - 0.139, top + 0.472], [0.20, 0.019, 0.012], ALLOY)
        for u in [-0.08, 0.08]:
            s.box([x + u, y - 0.13, top + 0.472], [0.012, 0.023, 0.012], ALLOY)
        s.box([x, y + 0.04, top - 0.413], [0.489, 0.12, 0.80], body)
        s.box([x, y - 0.033, top - 0.055], [0.22, 0.017, 0.012], ALLOY)


def vessel(s, x, y, z, h, r, body, cap):
    s.disk([x, y, z + 0.36 * h], r, 0.72 * h, body)
    s.oval([x, y, z + 0.71 * h], [r, r, h * 0.14], body)
    s.disk([x, y, z + 0.824 * h], r * 0.52, 0.112 * h, body)
    s.disk([x, y, z + 0.935 * h], r * 0.62, 0.13 * h, cap)
    s.disk([x, y, z + 0.39 * h], r + 0.0006, 0.32 * h, MILK)
    s.disk([x, y, z + 0.54 * h], r + 0.0009, 0.033 * h, cap)
    for k in range(3):
        s.box(
            [x, y - r - 0.001, z + h * (0.318 + 0.054 * k)],
            [r * (0.69 + k * 0.134), 0.0013, 0.002],
            INK,
        )


def reagents(s, x, y, z, count):
    for i in range(count):
        h = [0.21, 0.17, 0.245, 0.135, 0.174][i % 5]
        vessel(
            s,
            x + i * 0.097,
            y,
            z,
            h,
            0.037 if h > 0.15 else 0.029,
            [(0.31, 0.124, 0.038), (0.49, 0.65, 0.68), (0.21, 0.33, 0.337)][i % 3],
            (SEA, RED, INK, SUN)[i % 4],
        )


def laboratory(s):
    casework(s, 0.795, 0.028)
    s.box([0.20, 0.47, -0.024], [5, 0.24, 0.048], (0.63, 0.663, 0.655))
    s.box([0.25, 0.581, 0.055], [5, 0.019, 0.11], (0.235, 0.358, 0.38))
    s.box([0.27, 0.59, 0.11], [5, 0.045, 0.006], ALLOY)
    for i in [-2, -1, 0, 1, 2]:
        reagents(s, 0.495 * i - 0.182, 0.72, 0.038, 5)
    # White enamel drawers, pencil shadow joint, routed edge trim and handles.
    for x in [0.041, 0.35, 0.66]:
        for k in range(3):
            z = -0.14 - 0.183 * k
            s.box([x, -0.352, z], [0.304, 0.034, 0.175], (0.56, 0.678, 0.694))
            s.box([x, -0.378, z + 0.039], [0.154, 0.021, 0.013], ALLOY)
            s.box([x, -0.361, z + 0.026], [0.173, 0.006, 0.027], INK)
    s.box([0.35, -0.361, -0.026], [0.95, 0.012, 0.014], SEA)
    for w in [0, 0.45]:
        for j in [-0.18, 0.16]:
            s.box([0.125 + w, j, -0.42], [0.45, 0.4, 0.76], (0.36, 0.448, 0.48))
    # Tip box and a standing sample rack behind the workspace.
    s.box([0.223, 0.216, 0.005], [0.138, 0.098, 0.010], INK)
    s.box([0.223, 0.216, 0.036], [0.132, 0.094, 0.051], (0.09, 0.345, 0.422))
    s.box([0.223, 0.216, 0.063], [0.135, 0.096, 0.009], PEARL)
    for i in range(10):
        for j in range(6):
            s.disk(
                [0.17 + 0.0118 * i, 0.187 + 0.0115 * j, 0.072],
                0.0044,
                0.009,
                (0.83, 0.586, 0.077),
                n=12,
            )
    for h in [0.005, 0.055]:
        s.box([0.433, 0.319, h], [0.218, 0.085, 0.009], MILK)
    for x in [0.335, 0.53]:
        s.box([x, 0.319, 0.031], [0.008, 0.078, 0.052], SEA)
    for i in range(6):
        for y in [0.301, 0.338]:
            x = 0.36 + i * 0.03
            h = 0.090 + 0.009 * (i % 2)
            s.disk([x, y, 0.018 + h / 2], 0.009, h, (0.36, 0.632, 0.68))
            s.disk([x, y, 0.021 + h], 0.010, 0.012, [INK, SEA, RED][i % 3])
            s.disk([x, y, 0.078], 0.0093, 0.012, MILK)
    for i in range(3):
        vessel(
            s,
            0.62 + 0.064 * i,
            0.386,
            0.0,
            0.142 + 0.032 * (i % 2),
            0.026,
            (0.325, 0.133, 0.049),
            INK,
        )
    # Bordered non-slip mat flush with the flask feet.
    s.box([0.43, -0.12, 0.00032], [0.365, 0.234, 0.00062], (0.096, 0.188, 0.226))
    for sign in [-1, 1]:
        s.box(
            [0.43, -0.12 + 0.106 * sign, 0.00068],
            [0.348, 0.0015, 0.00016],
            (0.34, 0.59, 0.62),
        )
    for i in range(33):
        s.box(
            [0.27 + i * 0.01, -0.219, 0.00071],
            [0.00057, 0.008 if i % 5 == 1 else 0.004, 0.00025],
            (0.41, 0.6, 0.617),
        )


def workshop(s):
    casework(s, 0.857, 0.018, wood=True)
    s.box([0.035, 0.16, -0.054], [0.915, 0.797, 0.036], WALNUT)
    for x in [-0.362, 0.398]:
        for y in [-0.171, 0.496]:
            s.box([x, y, -0.427], [0.059, 0.059, 0.714], OAK)
            s.box([x, y, -0.764], [0.067, 0.067, 0.074], INK)
    for i in range(-4, 5):
        x = i * 0.495
        s.box([x, 0.841, 0.138], [0.384, 0.17, 0.219], (0.591, 0.394, 0.201))
        s.box([x, 0.755, 0.154], [0.069, 0.004, 0.19], (0.727, 0.56, 0.365))
        s.box([x - 0.097, 0.751, 0.185], [0.080, 0.005, 0.046], MILK)
        for j in range(5):
            s.box([x - 0.13 + j * 0.009, 0.748, 0.185], [0.004, 0.002, 0.026], INK)
    # Side pegboard with two open wrenches and hex sockets, above a parts drawer.
    s.box([-1.001, 0, 0.25], [0.03, 5, 2.9], (0.736, 0.697, 0.567))
    s.box([-0.864, 0.244, 0.351], [0.038, 1.65, 0.783], (0.194, 0.346, 0.325))
    for j in range(24):
        for i in range(11):
            s.disk(
                [-0.843, -0.461 + j * 0.061, 0.05 + i * 0.06],
                0.006,
                0.004,
                INK,
                [0, 90, 0],
                n=10,
            )
    for i in range(6):
        y = -0.208 + 0.118 * i
        h = 0.262 - 0.022 * i
        s.box([-0.810, y, 0.496 - h / 2], [0.015, 0.028, h], ALLOY)
        for z in [0.496, 0.496 - h]:
            s.disk([-0.811, y, z], 0.037, 0.016, ALLOY, [0, 90, 0])
            s.disk([-0.801, y, z], 0.021, 0.005, INK, [0, 90, 0], n=6)
        s.disk([-0.806, y, 0.5], 0.009, 0.083, SUN, [0, 90, 0])
    s.box([-0.661, 0.18, -0.03], [0.418, 1.624, 0.060], OAK)
    for y in [-0.21, 0.083, 0.372]:
        s.box([-0.636, y, 0.06], [0.312, 0.259, 0.12], (0.535, 0.217, 0.09))
        s.box([-0.478, y, 0.067], [0.016, 0.137, 0.045], INK)
        s.box([-0.466, y, 0.074], [0.019, 0.11, 0.009], ALLOY)
    # Thin protective workmat with a bound edge.
    s.box([0.032, 0.154, -0.003], [0.96, 0.826, 0.006], (0.19, 0.27, 0.294))
    for x in [-0.436, 0.499]:
        s.box([x, 0.154, 0.00012], [0.002, 0.80, 0.00024], (0.628, 0.67, 0.629))
    for y in [-0.246, 0.55]:
        s.box([0.032, y, 0.00012], [0.934, 0.002, 0.00024], (0.628, 0.67, 0.629))
    for i in range(45):
        s.box(
            [-0.408 + 0.02 * i, -0.233, 0.00013],
            [0.0012, 0.016 if i % 5 == 0 else 0.008, 0.00026],
            (0.61, 0.646, 0.61),
        )


def garden(s):
    """Curved veined leaves, stems, flowering geraniums and terracotta pots."""
    rng = np.random.default_rng(19)
    greens = [
        (0.09, 0.265, 0.087),
        (0.164, 0.366, 0.115),
        (0.121, 0.22, 0.052),
        (0.196, 0.405, 0.162),
        (0.147, 0.305, 0.154),
    ]
    coral = (0.813, 0.159, 0.143)
    gold = (0.96, 0.61, 0.117)
    rose = (0.757, 0.349, 0.445)

    def blade(start, angle, length, lift, width, color):
        normal = np.r_[np.cos(angle), np.sin(angle), 0.0]
        side = np.r_[-normal[1], normal[0], 0.0]
        vertices = []
        faces = []
        for i in range(9):
            t = i / 8.0
            p = (
                start
                + length * t * normal
                + [0, 0, lift * t + 0.41 * length * np.sin(t * np.pi)]
            )
            w = width * (0.01 + np.sin(t * np.pi) ** 0.82)
            vertices.extend(
                [
                    p + k * side * w + [0.0, 0.0, abs(k) * 0.31 * w]
                    for k in (-1.0, 0.0, 1.0)
                ]
            )
            if i:
                j = 3 * i
                for k in [0, 1]:
                    faces.extend(
                        [
                            [j + k - 3, j + k, j + k + 1],
                            [j + k - 3, j + k + 1, j + k - 2],
                        ]
                    )
        leaf = trimesh.Trimesh(vertices, faces, process=False)
        back = leaf.copy()
        back.invert()
        back.apply_translation([0.0, 0.0, -0.00022])
        leaf = trimesh.util.concatenate([leaf, back])
        s.add(leaf, [0.0, 0.0, 0.0], color)
        for i in range(0, 8, 2):
            s.stem(vertices[3 * i + 1], vertices[3 * i + 7], 0.00059, greens[3])

    def planter(x, y, z, r, h, glaze, bloom):
        height = r * 1.85
        profile = [
            [0.0, 0.0],
            [r * 0.74, 0],
            [r * 0.77, 0.005],
            [r, 0.87 * height],
            [r * 1.07, 0.87 * height],
            [r * 1.07, 0.99 * height],
            [r * 1.04, height],
            [r * 0.94, height],
            [r * 0.91, height * 0.91],
            [r * 0.70, 0.006],
            [0.0, 0.006],
            [0.0, 0.0],
        ]
        s.add(
            trimesh.creation.revolve(np.array(profile), sections=40), [x, y, z], glaze
        )
        s.disk([x, y, z + 0.002], r * 1.09, 0.004, glaze)
        z += height - 0.007
        s.disk([x, y, z], r * 0.934, 0.005, (0.126, 0.078, 0.033))
        for j in range(5):
            a = 2.40 * j
            tip = np.r_[
                x + np.cos(a) * r * 0.85,
                y + np.sin(a) * r * 0.85,
                z + h * rng.uniform(0.59, 1.0),
            ]
            s.stem([x, y, z], tip, 0.002, greens[0])
            for k in range(5):
                start = tip + (np.r_[x, y, z] - tip) * (0.155 * k + 0.04)
                blade(
                    start,
                    a + 2.385 * k,
                    r * rng.uniform(1.25, 1.86),
                    rng.uniform(-0.5, 1.0) * r,
                    0.43 * r,
                    greens[(k + j) % 5],
                )
            if bloom and j < 4:
                for i in range(7):
                    theta = i * 2 * np.pi / 7
                    p = tip + 0.34 * r * np.r_[np.cos(theta), np.sin(theta), 0.19]
                    s.oval(
                        p,
                        [0.324 * r, 0.192 * r, 0.115 * r],
                        bloom,
                        [7, -21, np.degrees(theta)],
                    )
                s.oval(
                    tip + [0.0, 0.0, r * 0.076], [r * 0.23, r * 0.23, r * 0.182], gold
                )

    for i in range(-7, 8):
        s.box(
            [0.136 * i, 0.489, 0.29],
            [0.134, 0.008, 0.91],
            (0.49, 0.58, 0.511) if i % 2 else (0.457, 0.553, 0.475),
        )
    for level in [0.081, 0.29, 0.51]:
        s.box([0, 0.416, level - 0.006], [1.86, 0.145, 0.012], OAK)
        s.box([0, 0.344, level - 0.009], [1.86, 0.006, 0.019], WALNUT)
    for k in [-1, 1]:
        for x in [0.35, 0.68]:
            s.box([k * x, 0.461, 0.308], [0.018, 0.025, 0.526], WALNUT)
    for i in range(-4, 5):
        x = i * 0.158
        planter(
            x,
            0.404,
            0.29,
            0.034 + (i % 3) * 0.004,
            0.127 + (i % 2) * 0.027,
            [MILK, SEA, WALNUT][i % 3],
            [coral, None, rose, MILK, gold][i % 5],
        )
        if i < 0 or i > 1:
            planter(
                x,
                0.408,
                0.081,
                0.037,
                0.118,
                [WALNUT, OAK, MILK][i % 3],
                [None, rose, gold, None][i % 4],
            )
    for i in [-1, 1]:
        planter(
            0.333 * i,
            -0.006,
            0.044,
            0.049,
            0.15,
            SEA if i > 0 else WALNUT,
            coral if i > 0 else MILK,
        )
    # Faint seams between slats with countersunk plugs, away from both pots.
    for j in range(6):
        y = -0.25 + j * 0.103
        s.box([0, y, 0.04402], [0.974, 0.00125, 0.00004], WALNUT)
        for x in [-0.468, 0.468]:
            s.disk([x, y + 0.036, 0.04403], 0.0038, 0.00006, WALNUT)
    for i in range(38):
        x, y = rng.uniform(-0.26, 0.255), rng.uniform(-0.16, -0.079)
        s.oval([x, y, 0.0445], rng.uniform(0.00072, 0.003, 3), (0.204, 0.112, 0.049))


def instruments(s):
    casework(s, 0.997, 0.098)
    for i in range(-5, 6):
        x = i * 0.495
        if i % 3:
            # Bench supply with heat-sink slots, meter window and two controls.
            s.box([x, 0.948, 0.225], [0.393, 0.192, 0.234], (0.364, 0.489, 0.505))
            s.box([x, 0.847, 0.226], [0.381, 0.012, 0.211], PEARL)
            s.box([x - 0.06, 0.837, 0.246], [0.204, 0.016, 0.116], INK)
            for j in range(10):
                s.box(
                    [x - 0.146 + j * 0.019, 0.828, 0.249],
                    [0.0015, 0.002, 0.094],
                    (0.12, 0.254, 0.308),
                )
            for z in [0.183, 0.265]:
                s.disk([x + 0.119, 0.825, z], 0.03, 0.032, INK, [90, 0, 0])
                s.disk([x + 0.119, 0.808, z], 0.022, 0.004, ALLOY, [90, 0, 0])
            for j in range(7):
                s.box(
                    [x - 0.149 + 0.026 * j, 0.839, 0.158],
                    [0.014, 0.006, 0.008],
                    RED if j == 6 else SEA,
                )
        else:
            for k in range(3):
                s.box([x, 0.928, 0.154 + 0.095 * k], [0.405, 0.163, 0.091], SEA)
                s.box([x, 0.833, 0.169 + 0.095 * k], [0.12, 0.033, 0.015], ALLOY)
    # Slotted optical bench with longitudinal ground rails.
    for x in np.arange(-0.885, 0.91, 0.055):
        for y in [-0.202, 0.186, 0.239]:
            if x < -0.42 and y < 0:
                continue
            s.disk([x, y, 0.00306], 0.004, 0.00012, INK, n=12)
    for y in [0.145, 0.268]:
        s.box([0, y, 0.0031], [2.6, 0.005, 0.00018], ALLOY)
    for x in [-0.255, 0.255]:
        for side in [-1, 1]:
            for sy in [-1, 1]:
                s.disk([x + 0.194 * side, 0.088 * sy, 0.046], 0.009, 0.002, INK)
                s.disk([x + 0.194 * side, 0.088 * sy, 0.049], 0.006, 0.004, ALLOY, n=6)
            s.box([x + 0.009 * side, 0.062, 0.281], [0.002, 0.002, 0.361], INK)
            s.disk([x + 0.032 * side, 0.077, 0.081], 0.007, 0.009, ALLOY, n=6)
        s.box([x, 0, 0.004], [0.412, 0.199, 0.004], INK)
        s.box([x, -0.112, 0.025], [0.214, 0.003, 0.023], ALLOY)
        s.box([x, -0.114, 0.025], [0.191, 0.002, 0.018], SEA if x < 0 else RED)
        for dx in (-0.087, 0.087):
            s.disk([x + dx, -0.116, 0.025], 0.003, 0.002, ALLOY, [90, 0, 0])
        # Fixed angle scale concentric to the actual pivot, behind the sweep.
        for j in range(-46, 47, 2):
            a = np.deg2rad(j)
            s.box(
                [x + 0.207 * np.sin(a), 0.042, 0.476 - 0.207 * np.cos(a)],
                [0.008, 0.005, 0.038],
                MILK,
                [0, -j, 0],
            )
            u = 0.196 if j % 10 == 0 else 0.194
            s.box(
                [x + u * np.sin(a), 0.038, 0.476 - u * np.cos(a)],
                [0.0026, 0.002, 0.016 if j % 10 == 0 else 0.009],
                RED if not j else INK,
                [0, -j, 0],
            )
        for sign in [-1, 1]:
            s.stem([x, 0.073, 0.429], [x + sign * 0.138, 0.044, 0.332], 0.0033, ALLOY)
        for y, r, h, color in [
            (-0.014, 0.016, 0.006, ALLOY),
            (-0.020, 0.010, 0.008, INK),
            (-0.025, 0.006, 0.004, ALLOY),
        ]:
            s.disk([x, y, 0.476], r, h, color, [90, 0, 0], n=6 if r < 0.008 else 36)
    for dx in [-0.032, 0.032]:
        s.disk([0.255 + dx, -0.057, 0.118], 0.006, 0.003, ALLOY, [90, 0, 0], n=6)
    for j in range(7):
        s.box([0.255, -0.0564, 0.084 + 0.009 * j], [0.047, 0.002, 0.0025], INK)


def logistics(s):
    s.box([0.0, 1.276, 0.46], [6, 0.05, 2.3], (0.452, 0.538, 0.542))
    for x in [-2.04, -1.02, 0.0, 1.02, 2.04]:
        for z in [0.021, 0.36, 0.723, 1.09]:
            s.box([x, 0.986, z], [1.0, 0.427, 0.019], OAK)
            s.box([x, 0.767, z - 0.006], [1.01, 0.028, 0.037], (0.672, 0.241, 0.034))
            for i in range(3):
                w = 0.23 + 0.029 * ((i + int(z * 100)) % 3)
                h = 0.173 + 0.038 * ((i + int(4 * z)) % 4)
                j = x + (i - 1) * 0.319
                s.box(
                    [j, 0.974, z + 0.0095 + h / 2],
                    [w, 0.324, h],
                    (0.508, 0.324, 0.169) if i != 1 else (0.412, 0.27, 0.147),
                )
                s.box(
                    [j, 0.974, z + 0.010 + h],
                    [0.049, 0.324, 0.001],
                    (0.709, 0.494, 0.288),
                )
                s.box(
                    [j, 0.811, z + 0.010 + h - 0.039],
                    [0.049, 0.002, 0.078],
                    (0.655, 0.455, 0.258),
                )
                s.box([j + 0.052, 0.810, z + 0.081], [0.082, 0.002, 0.061], MILK)
                for k in range(12):
                    s.box(
                        [j + 0.018 + k * 0.005, 0.808, z + 0.084],
                        [0.0015 + 0.001 * (k % 3), 0.001, 0.023],
                        INK,
                    )
        for y in [0.779, 1.174]:
            s.box([x - 0.507, y, 0.683], [0.035, 0.036, 1.366], INK)
            for z in [0.34, 0.702, 1.07]:
                s.disk([x - 0.507, y - 0.02, z], 0.008, 0.005, ALLOY, [90, 0, 0], n=6)
    for i in range(-6, 7):
        s.box([0.64 * i, 0, 0.00012], [0.0025, 2.9, 0.00023], (0.245, 0.275, 0.273))
    for i in range(-2, 3):
        s.box(
            [0, 0.64 * i - 0.328, 0.0001], [4.0, 0.0025, 0.0002], (0.245, 0.275, 0.273)
        )
    for y in [-0.211, 0.234]:
        s.box([0, y, 0.00024], [1.88, 0.018, 0.00041], (0.866, 0.505, 0.064))
    # Sleeper ties, captive hex bolts and reference marks on the inclined rail.
    tilt = Rotation.from_euler("y", 6, degrees=True)

    def along(x, y, z):
        return tilt.apply([x, y, z]) + [-0.64, 0.0, 0.245]

    for u in np.linspace(-0.155, 1.38, 17):
        s.box(along(u, 0, -0.025), [0.032, 0.289, 0.019], INK, [0, 6, 0])
        s.box(along(u, -0.113, 0.018), [0.015, 0.027, 0.024], ALLOY, [0, 6, 0])
        s.disk(along(u, -0.132, 0.016), 0.007, 0.008, INK, [90, 0, 0], n=6)
        s.box(along(u, -0.129, -0.006), [0.005, 0.003, 0.014], MILK, [0, 6, 0])
    for j in range(10):
        u = 0.462 + 0.086 * j
        s.box(
            along(u, -0.081, -0.0001),
            [0.069, 0.045, 0.015],
            (0.548, 0.168, 0.061),
            [0, 6, 0],
        )
        s.box(
            along(u, -0.130, -0.018),
            [0.069, 0.004, 0.009],
            (0.853, 0.257, 0.033),
            [0, 6, 0],
        )
    for u in [-0.07, 0.371, 0.948, 1.327]:
        for y in [-0.107, 0.107]:
            x, _, z = along(u, y, -0.025)
            s.box([x, y, z / 2], [0.024, 0.025, z], INK)
            s.box([x, y, 0.012], [0.076, 0.051, 0.024], ALLOY)
            for sign in [-1, 1]:
                s.disk([x + sign * 0.027, y, 0.025], 0.006, 0.005, INK, n=6)
            s.stem(
                [x, y, 0.026],
                along(u + 0.12 * (1 if u < 0.62 else -1), y, -0.029),
                0.007,
                ALLOY,
            )
    for j in range(8):
        s.box(
            along(1.404, -0.115 + 0.032 * j, 0.068),
            [0.003, 0.014, 0.084],
            SUN,
            [0, 6, 0],
        )
