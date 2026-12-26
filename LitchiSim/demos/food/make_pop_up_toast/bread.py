"""Convex bread silhouette with a crust rim and a procedurally porous crumb."""

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

HEIGHT = 0.094
OUTLINE = np.array(
    [
        [-0.049, -0.047],
        [0.049, -0.047],
        [0.052, -0.041],
        [0.054, 0.013],
        [0.056, 0.027],
        [0.054, 0.035],
        [0.049, 0.041],
        [0.037, 0.045],
        [0.018, 0.047],
        [-0.018, 0.047],
        [-0.038, 0.045],
        [-0.050, 0.040],
        [-0.056, 0.033],
        [-0.056, 0.025],
        [-0.053, 0.013],
        [-0.051, -0.040],
    ]
)


def crumb_texture():
    rng = np.random.default_rng(345)
    broad = gaussian_filter(rng.normal(size=(320, 360)), 9)
    shade = 170 * broad + 4 * rng.normal(size=broad.shape)
    img = Image.fromarray(np.uint8(np.clip([228.0, 199.0, 147.0] + shade[:, :, None], 0, 255)))
    pen = ImageDraw.Draw(img)
    for _ in range(1800):
        x, y = rng.integers([0, 0], [360, 320])
        r = rng.choice([0.6, 0.9, 1.3, 2.1, 2.7])
        col = (int(rng.integers(156, 197)), int(rng.integers(128, 161)), int(rng.integers(86, 122)))
        pen.ellipse((x - r, y - r * 0.7, x + r, y + r * 0.8), fill=col)
    return np.asarray(img)


def add_slice(spec, center):
    body = spec.worldbody.add_body(name="slice", pos=center)
    body.add_freejoint(name="slice_free")
    for name, scale, half, mass, color in (
        ("crust", 1.0, 0.0066, 0.030, [0.64, 0.34, 0.14, 1]),
        ("crumb", 0.915, 0.00685, 0, [0.86, 0.73, 0.51, 1]),
    ):
        outline = OUTLINE * scale
        v = np.array([[x, y, z] for y in (-half, half) for x, z in outline])
        count = len(outline)
        faces = []
        for i in range(1, count - 1):
            faces.extend(((0, i, i + 1), (count, count + i + 1, count + i)))
        for i in range(count):
            j = (i + 1) % count
            faces.extend(((i, i + count, j), (j, i + count, j + count)))
        spec.add_mesh(name=name, uservert=v.ravel().tolist(), userface=np.ravel(faces).tolist())
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=name,
            mass=mass,
            rgba=color,
            contype=int(mass > 0),
            conaffinity=int(mass > 0),
            condim=4,
        )
