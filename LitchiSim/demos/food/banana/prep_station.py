"""Counter, fixtures and three views of the intact bimanual peeling rig."""

from collections import defaultdict

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

# These source objects describe the old white table and arm plinth. The
# replacement has the same working height and supports both original bases.
FURNITURE = {
    "Extruded.001",
    "Extruded.002",
    "Solid_11",
    "Solid_12",
    "Solid_13",
    "Cube",
    "Plane",
}


def fixtures(bases=None):
    groups = defaultdict(list)

    def block(color, size, center):
        groups[color].append(
            trimesh.creation.box(extents=size).apply_translation(center)
        )

    def lathe(color, outline, center):
        groups[color].append(
            trimesh.creation.revolve(np.array(outline), sections=64).apply_translation(
                center
            )
        )

    wood = (
        (0.50, 0.30, 0.15),
        (0.55, 0.35, 0.19),
        (0.46, 0.28, 0.15),
        (0.53, 0.32, 0.16),
    )
    sage, trim = (0.104, 0.207, 0.19), (0.14, 0.17, 0.16)
    ceramic, clay = (0.81, 0.77, 0.65), (0.48, 0.19, 0.105)
    # Leave space below and in front of the fruit for the downward stroke.
    block(sage, (1.54, 0.84, 0.527), (-0.17, -0.712, -0.1365))
    block(trim, (1.54, 0.86, 0.01), (-0.17, -0.712, 0.132))
    for i in range(16):
        block(
            wood[(i * 3 + i // 5) % 4],
            (1.61, 0.055, 0.04),
            (-0.17, -1.125 + 0.055 * i, 0.157),
        )
    block(trim, (1.54, 0.53, 0.405), (-0.17, 0.031, -0.1975))
    # Material break under the two existing bases.
    anchors = [base[:2] for base in bases] if bases else [(-.602, .038), (.198, -.001)]
    for x, y in anchors:
        block((0.29, 0.31, 0.30), (0.275, 0.218, 0.016), (x, y, -0.003))
    block((0.17, 0.22, 0.21), (7.0, 9.0, 0.05), (0.0, 0.0, -0.425))
    for y in (1.70, -3.65):
        block((0.285, 0.345, 0.304), (7.0, 0.06, 3.0), (0.0, y, 0.92))
        inset = np.sign(y)
        for i in range(-6, 7):
            x = 0.48 * i
            block(sage, (0.475, 0.08, 0.65), (x, y - 0.05 * inset, 0.865))
            block(
                (0.71, 0.58, 0.35), (0.14, 0.022, 0.012), (x, y - 0.10 * inset, 0.584)
            )
        block(wood[1], (6.3, 0.28, 0.025), (0.0, y - 0.17 * inset, 0.427))
        block(wood[2], (6.3, 0.30, 0.045), (0.0, y - 0.17 * inset, 0.20))
        block(sage, (6.3, 0.30, 0.57), (0.0, y - 0.17 * inset, -0.108))
    for x in (-3.0, 3.0):
        block((0.28, 0.32, 0.30), (0.06, 4.0, 3.0), (x, 0.0, 0.91))
    # A turned ceramic bowl below the working hand, a board, and nested prep dishes.
    bowl = [
        (0.0, 0.0),
        (0.052, 0.0),
        (0.055, 0.008),
        (0.069, 0.012),
        (0.090, 0.032),
        (0.103, 0.063),
        (0.104, 0.072),
        (0.101, 0.074),
        (0.098, 0.071),
        (0.095, 0.061),
        (0.082, 0.036),
        (0.064, 0.019),
        (0.049, 0.013),
        (0.0, 0.013),
    ]
    lathe(ceramic, bowl, (-0.042, -0.517, 0.177))
    for i in range(12):
        block(wood[i % 3], (0.03, 0.25, 0.019), (-0.655 + i * 0.03, -0.59, 0.1865))
    for i in range(3):
        lathe(ceramic, np.array(bowl) * 0.76, (0.315, -0.515, 0.177 + i * 0.019))
    lathe(
        clay,
        [
            (0.0, 0.0),
            (0.052, 0.0),
            (0.07, 0.122),
            (0.075, 0.125),
            (0.075, 0.135),
            (0.064, 0.135),
            (0.064, 0.122),
            (0.06, 0.118),
            (0.0, 0.118),
        ],
        (-0.72, -0.464, 0.177),
    )
    for i in range(18):
        angle = 2.4 * i
        direction = np.array([np.cos(angle), np.sin(angle), 1.3 + i % 4 * 0.45])
        tip = np.array([-0.72, -0.464, 0.29]) + direction * 0.072
        groups[(0.096, 0.21, 0.074)].append(
            trimesh.creation.cylinder(
                radius=0.002, segment=[[-0.72, -0.464, 0.29], tip], sections=8
            )
        )
        leaf = trimesh.creation.icosphere(subdivisions=2)
        leaf.apply_scale((0.017, 0.004, 0.041))
        leaf.apply_transform(trimesh.transformations.euler_matrix(0.0, 0.84, angle))
        groups[(0.11, 0.28, 0.072) if i % 2 else (0.076, 0.213, 0.055)].append(
            leaf.apply_translation(tip)
        )
    for i, (color, pieces) in enumerate(groups.items()):
        yield f"prep_{i}", color, trimesh.util.concatenate(pieces)


def register(frontend, bases=None):
    names = []
    for name, color, mesh in fixtures(bases):
        frontend.add_mesh(name, mesh.vertices, mesh.faces, color=color, solid=True)
        names.append(name)
    return names


def camera(t):
    """Show both bases first. Cut to the opening side before the neck ruptures."""

    def ease(begin, end):
        u = np.clip((t - begin) / (end - begin), 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    if t < 1.0:
        azimuth = -80.0
        elevation = 15.0
        distance = 2.65 - 0.42 * ease(0.0, 1.5)
        target = np.array([-0.137, -0.33, 0.45])
    elif t < 7.55:
        turn = ease(4.0, 7.5)
        azimuth = 54.0 - 23.0 * turn
        elevation = 19.0 + 7.0 * turn
        distance = 0.41 + 0.018 * turn
        target = np.array([0.002, -0.43, 0.697])
    else:
        turn = ease(7.5, 12.5)
        azimuth = 82.0 + 17.0 * turn
        elevation = -13.0 - 10.0 * turn
        distance = 0.473 - 0.041 * turn
        target = np.array([-0.028 - 0.018 * turn, -0.435, 0.656])
    a, e = np.deg2rad([azimuth, elevation])
    outward = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    rotation = np.column_stack([right, np.cross(outward, right), outward])
    return target + distance * outward, Rotation.from_matrix(rotation).as_quat()
