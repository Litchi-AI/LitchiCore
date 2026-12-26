"""A knotted basket with a flexible cord between each pair of knots."""

import numpy as np

from litchisim.engine.backend.custom.fibers import (
    FiberNetwork,
    FiberParameters,
    fiber_forces,
    validate_explicit_fiber_stability,
)

from .scene import HOOP, HZ, RIM, E

N = 10
LAYERS = 5
MASS = 0.000052
RADIUS = 0.00088


class Mesh:
    def __init__(self):
        rows = []
        edges = []
        for j, r in enumerate([RIM, 0.043, 0.034, 0.029, 0.0255, 0.0238]):
            angle = (np.arange(N) + 0.5 * (j % 2)) * np.pi * 2 / N
            rows.append(
                HOOP
                + np.c_[r * np.cos(angle), r * np.sin(angle), angle * 0 - 0.017 * j]
            )
            if j:
                for i in range(N):
                    b = j * N + i
                    for shift in (0, 1 if j % 2 else -1):
                        edges.append([(j - 1) * N + (i + shift) % N, b])
                    if j in (2, 4, 5):
                        edges.append([b, j * N + (i + 1) % N])
        self.rest = np.vstack(rows)
        edges = np.array(edges)
        ref = np.linalg.norm(self.rest[edges[:, 1]] - self.rest[edges[:, 0]], axis=1)
        self.mat = FiberParameters(fiber_damping_N_s_m=0.016)
        self.net = FiberNetwork(edges, ref, 0.89 / ref)
        validate_explicit_fiber_stability(
            self.net,
            np.full(len(self.rest), MASS / self.mat.area_density_kg_m2),
            1 / HZ,
            self.mat,
        )
        self.slice = slice(-7 - 3 * LAYERS * N, -7)
        self.dofs = slice(-6 - 3 * LAYERS * N, -6)

    def add(self, root, b):
        names = []
        for i, p in enumerate(self.rest):
            name = f"knot{i}"
            names.append(name)
            node = E(b, "body", name=name, pos=p)
            if i >= N:
                E(
                    node,
                    "inertial",
                    pos=[0, 0, 0],
                    mass=MASS,
                    diaginertia=np.full(3, 0.4 * MASS * RADIUS**2),
                )
                for a in np.eye(3):
                    E(
                        node,
                        "joint",
                        type="slide",
                        axis=a,
                        armature=0,
                        damping=0,
                        limited="false",
                    )
        flex = E(
            E(root, "deformable"),
            "flex",
            name="basket",
            dim=1,
            radius=RADIUS,
            body=" ".join(names),
            element=" ".join(map(str, self.net.edges.ravel())),
        )
        E(
            flex,
            "contact",
            contype=16,
            conaffinity=0,
            priority=3,
            selfcollide="none",
            friction=[0.34, 0.00005, 0.00002],
            solref=[0.00072, 0.7],
            solimp=[0.94, 0.993, 0.00045],
        )

    def points(self, q):
        p = self.rest.copy()
        p[N:] += q[self.slice].reshape(-1, 3)
        return p

    def forces(self, d):
        x = self.points(d.qpos)
        v = np.zeros_like(x)
        v[N:] = d.qvel[self.dofs].reshape(-1, 3)
        forces = fiber_forces(x, v, self.net, self.mat)
        d.qfrc_applied[self.dofs] = forces[N:].ravel()
