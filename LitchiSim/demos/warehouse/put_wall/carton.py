"""Rigid courier cartons with the shipping label on the taped top face."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CartonSpec:
    length: float
    width: float
    height: float
    mass: float
    base: str
    accent: str
    ink: str = "#453626"
    roughness: float = .72


CARTONS = {
    "carton_flat": CartonSpec(.117, .083, .038, .103, "#b88b5c", "#ad794b"),
    "carton_small": CartonSpec(.136, .093, .038, .149, "#c69e70", "#b98c58"),
}


@dataclass(frozen=True)
class Carton:
    points: np.ndarray
    faces: np.ndarray
    uv: np.ndarray

    def label_pose(self, points):
        top = points[4:]
        # Barcode centroid in top-face material coordinates.
        center = top[0] + .58 * (top[1] - top[0]) + .48 * (top[3] - top[0])
        normal = np.cross(top[1] - top[0], top[3] - top[0])
        return center, normal / np.linalg.norm(normal)


def make_carton(spec: CartonSpec) -> Carton:
    length, y, z = spec.length, spec.width / 2., spec.height / 2.
    points = np.array([
        (0., -y, -z), (length, -y, -z), (length, y, -z), (0., y, -z),
        (0., -y, z), (length, -y, z), (length, y, z), (0., y, z),
    ])
    faces = np.array([
        (4, 5, 6), (4, 6, 7),                         # top
        (0, 2, 1), (0, 3, 2),                         # bottom
        (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),   # sides
        (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
    ], dtype=np.int32)
    uv = np.tile(((0., 0.), (1., 0.), (1., 1.), (0., 1.)), (2, 1))
    return Carton(points, faces, uv)
