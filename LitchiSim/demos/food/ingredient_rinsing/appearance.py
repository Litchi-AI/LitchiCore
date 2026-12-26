"""Reproducible surface details for the sink and the moulded fibre dish."""

import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw
from pxr import Sdf, UsdShade
from scipy.ndimage import gaussian_filter

from demos.food.lime_slicing.bar import STEEL, Counter
from demos.food.lime_slicing.citrus import bind, material

from .model import DIVIDER, DRAIN, STRAINERS, TRAY


def finish_maps(look, name, colour, roughness, metallic):
    rng = np.random.default_rng(644 if metallic else 645)
    n = 768

    def noise(sigma):
        a = gaussian_filter(rng.standard_normal((n, n)), sigma, mode="wrap")
        return a / a.std()

    fine = noise(0.52)
    band = noise((17, 0.67))
    cloud = noise(20)
    if metallic:
        # A brushed finish with overlapping dishwasher scratches.
        marks = Image.new("L", (n, n))
        brush = ImageDraw.Draw(marks)
        for _ in range(620):
            x, y = rng.uniform(-0.1, 1.1, 2) * n
            r = rng.uniform(60, 460)
            a = rng.uniform(0, 360)
            brush.arc((x - r, y - r, x + r, y + r), a, a + rng.uniform(2, 24), 255)
        scratches = np.asarray(marks) / 255.0
        value = 3 * fine + 5 * band + 4 * cloud + 3 * noise(5) + 20 * scratches
        height = 0.024 * fine + 0.052 * band + 0.09 * cloud - 0.21 * scratches
    else:
        grain = noise((33, 3.5))
        value = 5 * fine + 2 * band + 5 * cloud + 6 * grain
        height = 0.072 * fine + 0.046 * band + 0.14 * grain
    rgb = np.clip(colour + value[..., None], 0, 255)
    dy, dx = np.gradient(height)
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    for suffix, pixels in [("", rgb), ("_n", 127.5 * (normal + 1))]:
        Image.fromarray(pixels.astype("uint8")).save(
            look.folder / f"{name}{suffix}.png"
        )
    mat = material(look.s, look.folder, name, roughness)
    if metallic:
        sh = UsdShade.Shader.Get(look.s, mat.GetPath().AppendChild("surface"))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.82)
    return mat


class WashCounter(Counter):
    def __init__(self, look):
        super().__init__(look)
        self.steel = finish_maps(look, "Brushed", [144, 144, 137], 0.26, True)
        self.fibre = finish_maps(look, "Fibre", [201, 158, 101], 0.39, False)

    def mesh(self, v, f, col=STEEL, finish="steel", parent="/World/Bar", smooth=False):
        # Colour the rigid shells and fingertip pads without replacing the hand.
        if parent.startswith(("/World/left_", "/World/right_")):
            col = (0.032, 0.158, 0.51) if col[0] > 0.5 else (0.006, 0.045, 0.14)
        mesh = super().mesh(v, f, col, finish, parent, smooth)
        if parent == "/World/dish" and finish == "porcelain":
            texture, pitch = self.fibre, 0.225
        elif parent == "/World/Bar" and finish == "steel":
            texture, pitch = self.steel, 0.377
        else:
            return mesh
        # Oblique projection carries the grain over curved walls and rolled edges.
        uv = (v[:, :2] + v[:, 2, None] * [0.69, 0.77]) / pitch + 0.5
        bind(mesh, texture, uv)
        return mesh


def sink_beads(bar, water):
    """Small residual beads on the steel away from the jet and the rails."""
    rng = np.random.default_rng(913)
    p = rng.uniform([-0.186, -0.244], [0.186, 0.244], (950, 2))
    x, y = p.T
    open_floor = (np.abs(np.abs(x - TRAY[0]) - 0.085) > 0.012) | (
        np.abs(y - TRAY[1]) > 0.067
    )
    for centre in STRAINERS:
        open_floor &= x * x + (y - centre) ** 2 > 0.052**2
    p = p[open_floor & (np.abs(y - DIVIDER) > 0.025)]
    # A wet streak runs along the raised lip between bowls.
    seam = rng.uniform([-0.208, DIVIDER - 0.014], [0.208, DIVIDER + 0.014], (160, 2))
    z = np.r_[np.full(len(p), DRAIN), np.full(len(seam), -0.012)]
    p = np.vstack([p, seam])
    r = np.minimum(0.00038 + rng.exponential(0.0008, len(p)), 0.0036)
    shape = tm.creation.icosphere(subdivisions=1)
    v = r[:, None, None] * shape.vertices * [0.85, 1.23, 0.64]
    v[:, :, :2] += p[:, None, :]
    v[:, :, 2] += z[:, None]
    f = shape.faces + np.arange(len(p))[:, None, None] * len(shape.vertices)
    bar.mesh(v.reshape(-1, 3), f.reshape(-1, 3), water, "polish", smooth=True)
