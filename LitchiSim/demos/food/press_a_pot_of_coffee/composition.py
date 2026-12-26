"""A side view that follows the descending hand to the filter and grounds."""

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from litchisim.render.scene_camera import PerspectiveCamera
from demos.food.newton_mpm_pour.cups import make_cup_mesh
from demos.food.meat_cutting.materials import wood_texture
from litchisim.assets.curves import tube_mesh


def slate():
    rng = np.random.default_rng(569)
    raw = rng.normal(size=(512, 768))
    grain = gaussian_filter(raw, 17)
    grain = grain / (grain.std() + 1.0e-9)
    return np.uint8(
        np.clip(
            np.array([96, 105, 105]) + (2.1 * grain + 0.85 * raw)[:, :, None], 0, 255
        )
    )


def walnut():
    wood = wood_texture().astype(float)
    return np.uint8(np.clip(wood * np.array([0.52, 0.48, 0.44]), 0, 255))


def add_cup(spec):
    from .appearance import add_detail

    cup = make_cup_mesh(0.055, 0.033, 0.024, 0.0035, sections=72)
    cup.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    position = np.array([-0.108, 0.0, 0.0043])
    cup.apply_translation(position)
    # Keep the cup open. The individual staves stop the glass shell at the lip.
    import mujoco

    for i, angle in enumerate(np.arange(24) * np.pi / 12):
        spec.worldbody.add_geom(
            name=f"cup_wall_{i}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[
                -0.108 + 0.026 * np.cos(angle),
                0.026 * np.sin(angle),
                0.006,
                -0.108 + 0.035 * np.cos(angle),
                0.035 * np.sin(angle),
                0.058,
            ],
            size=[0.0037, 0.0, 0.0],
            rgba=[0, 0, 0, 0],
        )
    angle = np.linspace(-np.pi / 2, np.pi / 2, 37)
    height = 0.028 + 0.016 * np.sin(angle)
    radial = 0.022 + 0.009 * height / 0.055 + 0.017 * np.cos(angle)
    arc = np.c_[-0.68 * radial, np.sqrt(1.0 - 0.68**2) * radial, height]
    v, f = tube_mesh(arc + position, 0.0034, 10)
    handle = trimesh.Trimesh(v, f, process=False)
    add_detail(
        spec,
        spec.worldbody,
        "cup",
        trimesh.util.concatenate((cup, handle)),
        (0.72, 0.62, 0.46),
    )
    saucer = trimesh.creation.revolve(
        [
            [0, 0.001],
            [0.030, 0.001],
            [0.047, 0.0034],
            [0.048, 0.0050],
            [0.046, 0.0061],
            [0.028, 0.0044],
            [0, 0.0044],
        ],
        sections=72,
    )
    saucer.apply_translation([*position[:2], 0])
    add_detail(spec, spec.worldbody, "saucer", saucer, (0.69, 0.61, 0.48))


class PressCamera(PerspectiveCamera):
    def update(self, frontend, depth):
        if not hasattr(frontend, "update_camera_pose"):
            return
        x = np.clip(depth / 0.095, 0.0, 1.0)
        follow = x * x * (3.0 - 2.0 * x)
        eye = (
            self.target
            + (self.eye - self.target) * (1 - 0.33 * follow)
            - [0, 0, 0.052 * follow]
        )
        frontend.update_camera_pose(self.name, eye, self.rotation)
