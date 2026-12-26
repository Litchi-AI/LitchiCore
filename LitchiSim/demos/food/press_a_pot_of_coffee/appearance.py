"""Optical surfaces and coarse grounds retained by the solved screen."""

from litchisim.assets.curves import tube_mesh
import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def add_detail(spec, body, name, mesh, color):
    spec.add_mesh(name=name, uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel())
    body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=name,
        mass=0.0,
        contype=0,
        conaffinity=0,
        rgba=[*color, 1.0],
    )


def turned(profile):
    return trimesh.creation.revolve(np.asarray(profile), sections=96)


def add_filter_and_brew(spec):
    pot = spec.body("pot")
    plunger = spec.body("plunger")
    add_detail(
        spec,
        pot,
        "guide_eye",
        turned(
            [
                (0.0025, 0.137),
                (0.0061, 0.137),
                (0.0061, 0.1387),
                (0.0049, 0.1392),
                (0.0025, 0.1392),
                (0.0025, 0.137),
            ]
        ),
        (0.49, 0.43, 0.32),
    )
    add_detail(
        spec,
        plunger,
        "screen_rim",
        turned(
            [
                (0.0354, -0.0014),
                (0.0368, -0.00155),
                (0.03764, -0.00130),
                (0.03774, -0.00075),
                (0.03774, 0.00275),
                (0.03755, 0.0034),
                (0.0362, 0.00365),
                (0.0354, 0.0030),
                (0.0354, -0.0014),
            ]
        ),
        (0.91, 0.90, 0.84),
    )
    add_detail(
        spec,
        plunger,
        "filter_hub",
        turned(
            [
                (0, 0.0014),
                (0.008, 0.0014),
                (0.008, 0.0045),
                (0.005, 0.0068),
                (0.004, 0.0095),
                (0, 0.0095),
            ]
        ),
        (0.77, 0.78, 0.73),
    )
    theta = np.linspace(0, 2 * np.pi, 1081)
    rr = 0.0366 + 0.00053 * np.cos(120 * theta)
    spring = np.c_[rr * np.cos(theta), rr * np.sin(theta), 0.0014 + 0.00057 * np.sin(120 * theta)]
    vert, face = tube_mesh(spring, 0.00025, 5)
    add_detail(
        spec, plunger, "filter_spring", trimesh.Trimesh(vert, face, process=False), (0.69, 0.65, 0.55)
    )
    # A pierced cross plate supports the wire cloth against the grounds.
    spokes = []
    for a in np.arange(4) * np.pi / 2 + 0.44:
        part = trimesh.creation.box(extents=[0.031, 0.0038, 0.0007])
        part.apply_transform(trimesh.transformations.rotation_matrix(0.14, [0, 1, 0]))
        part.apply_translation([0.0205, 0, 0.0054])
        part.apply_transform(trimesh.transformations.rotation_matrix(a, [0, 0, 1]))
        spokes.append(part)
    add_detail(spec, plunger, "cross_plate", trimesh.util.concatenate(spokes), (0.86, 0.84, 0.77))


def strainer_weave():
    y, x = np.mgrid[:512, :512]
    a = 2 * np.pi * x / 6.5
    b = 2 * np.pi * y / 6.5
    wire = np.maximum(np.cos(a), np.cos(b))
    pixels = 85 + 91 * np.maximum(wire, 0) + 13 * np.cos(0.5 * a) * np.cos(0.5 * b)
    return np.uint8(np.clip(pixels[:, :, None] * np.array([1.04, 1.02, 0.99]), 0, 255))


def glass(ior, color, depth, roughness):
    return {
        "omni_glass": {
            "glass_color": list(color),
            "reflection_color": [1.0, 1.0, 1.0],
            "thin_walled": False,
            "glass_ior": ior,
            "depth": depth,
            "frosting_roughness": roughness,
            "enable_opacity": False,
            "cutout_opacity": 1.0,
        }
    }


class RetainedGrounds:
    """Lightweight grain tracers with a unilateral boundary at the lowest measured screen."""

    levels = np.linspace(0.027, 0.097, 9)

    def register(self, frontend):
        rng = np.random.default_rng(719)
        for i in range(len(self.levels)):
            pieces = []
            for _ in range(19):
                a = rng.uniform(0.0, 2 * np.pi)
                r = 0.0367 * np.sqrt(rng.random())
                grain = trimesh.creation.icosphere(subdivisions=0)
                grain.vertices *= rng.uniform(0.00030, 0.00087, 3)
                grain.apply_translation([r * np.cos(a), r * np.sin(a), rng.uniform(-0.0018, 0.0018)])
                pieces.append(grain)
            mesh = trimesh.util.concatenate(pieces)
            color = (0.070 + 0.011 * (i % 3), 0.032 + 0.007 * (i % 3), 0.016)
            frontend.add_mesh(f"grounds_{i}", mesh.vertices, mesh.faces, color=color, solid=True)

    def snapshot(self, frontend, world):
        rot = world.pot.xmat.reshape(3, 3)
        quat = Rotation.from_matrix(rot).as_quat()
        ceiling = 0.120 - world.max_depth - 0.0014
        for i, start in enumerate(self.levels):
            packed = (len(self.levels) - i) * 0.00030 + 0.0019
            height = min(start, ceiling - packed)
            frontend.update_pose(f"grounds_{i}", world.pot.xpos + rot[:, 2] * height, quat)
