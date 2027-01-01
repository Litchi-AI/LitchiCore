"""Reproducible surface details for the sink and the moulded fibre dish."""

import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw
from pxr import Sdf, UsdShade
from scipy.ndimage import gaussian_filter

from demos.food.lime_slicing.bar import STEEL, Counter
from demos.food.lime_slicing.citrus import bind, material

from .model import DIVIDER, DRAIN, STRAINERS, TRAY


def save_normal(file, height):
    dy, dx = np.gradient(height)
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    Image.fromarray((127.5 * (normal + 1)).astype("uint8")).save(file)


def roughness_map(stage, folder, mat, name, gloss):
    """Save a scalar map and connect its red channel to the surface roughness."""
    Image.fromarray(np.clip(gloss * 255, 0, 255).astype("uint8")).save(
        folder / f"{name}_r.png"
    )
    sh = UsdShade.Shader.Get(stage, mat.GetPath().AppendChild("surface"))
    uv = UsdShade.Shader.Get(stage, mat.GetPath().AppendChild("texcoord"))
    tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("roughness"))
    tex.CreateIdAttr("UsdUVTexture")
    ty = Sdf.ValueTypeNames
    tex.CreateInput("file", ty.Asset).Set(Sdf.AssetPath(f"./{folder.name}/{name}_r.png"))
    tex.CreateInput("st", ty.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    tex.CreateInput("sourceColorSpace", ty.Token).Set("raw")
    for axis in ("wrapS", "wrapT"):
        tex.CreateInput(axis, ty.Token).Set("repeat")
    tex.CreateOutput("r", ty.Float)
    sh.GetInput("roughness").ConnectToSource(tex.ConnectableAPI(), "r")


def finish_maps(look, name, colour, roughness, metallic):
    rng = np.random.default_rng(644 if metallic else 645)
    n = 2048 if name in ("Brushed", "Fibre") else 1024

    def noise(sigma):
        a = gaussian_filter(rng.standard_normal((n, n), dtype="f"), sigma, mode="wrap")
        return a / a.std()

    fine = noise(0.52)
    cloud = noise(14)
    marks = Image.new("L", (n, n))
    brush = ImageDraw.Draw(marks)
    if metallic:
        band = noise((33, 0.68))
        for _ in range(980):
            x, y = rng.uniform(-0.1, 1.1, 2) * n
            r = rng.uniform(105, 1300)
            a = rng.uniform(0, 360)
            brush.arc((x - r, y - r, x + r, y + r), a, a + rng.uniform(2, 22), 255)
        scratches = np.asarray(marks, dtype="f") / 255
        value = 2 * fine + 4 * band + 3 * cloud + 6 * scratches
        height = 0.016 * fine + 0.041 * band + 0.04 * cloud - 0.07 * scratches
        # Dried droplets and thumbprints modulate gloss more than colour.
        marks = Image.new("L", (n, n))
        brush = ImageDraw.Draw(marks)
        for _ in range(270):
            x, y = rng.uniform(0, n, 2)
            r = rng.exponential(7) + 2
            brush.ellipse((x - r, y - r, x + r, y + r), fill=52, outline=163, width=2)
        for _ in range(7):
            x, y = rng.uniform(0, n, 2)
            angle = rng.uniform(0, 360)
            for r in range(3, 46, 3):
                brush.arc((x - r, y - 1.4 * r, x + r, y + 1.4 * r), angle, angle + 170, 170)
        residue = gaussian_filter(np.asarray(marks, dtype="f"), 0.85) / 255
        gloss = roughness + 0.02 * band + 0.02 * cloud + 0.105 * residue + 0.07 * scratches
    elif name == "Fibre":
        # Curled pulp fibres lie in every direction with sparse husk flecks.
        # All noise is isotropic so the pressed sheet cannot read as timber.
        for _ in range(15000):
            x, y = rng.uniform(0, n, 2)
            r, a = rng.uniform(9, 46), rng.uniform(0, 360)
            span = np.rad2deg(rng.uniform(10, 38) / r)
            box = (x - r, y - r, x + r, y + r)
            brush.arc(box, a, a + span, int(rng.integers(70, 250)), 2)
        husk = Image.new("L", (n, n))
        brush = ImageDraw.Draw(husk)
        for _ in range(1500):
            x, y = rng.uniform(0, n, 2)
            r, a = rng.uniform(1.0, 3.4), rng.uniform(0, np.pi)
            u, v = r * np.cos(a), r * np.sin(a)
            brush.line((x - u, y - v, x + u, y + v), int(rng.integers(90, 250)), 3)
        pulp = gaussian_filter(np.asarray(marks, dtype="f"), 0.7) / 255
        husk = gaussian_filter(np.asarray(husk, dtype="f"), 0.7) / 255
        felt = noise(4.5)
        value = 2.5 * fine + 4 * felt + 3 * cloud + 3 * noise(55) + 17 * pulp - 74 * husk
        height = 0.05 * fine + 0.34 * felt + 0.45 * pulp
        gloss = roughness + 0.03 * felt + 0.025 * cloud - 0.06 * pulp
    else:
        value = 1.6 * fine + 0.65 * cloud
        height = 0.024 * fine
        gloss = roughness + 0.021 * cloud + 0.016 * fine
    rgb = np.clip(colour + value[..., None], 0, 255)
    Image.fromarray(rgb.astype("uint8")).save(look.folder / f"{name}.png")
    save_normal(look.folder / f"{name}_n.png", height)
    mat = material(look.s, look.folder, name, roughness)
    if metallic:
        sh = UsdShade.Shader.Get(look.s, mat.GetPath().AppendChild("surface"))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.86)
    roughness_map(look.s, look.folder, mat, name, gloss)
    return mat


class WashCounter(Counter):
    def __init__(self, look):
        super().__init__(look)
        self.steel = finish_maps(look, "Brushed", [151, 152, 150], 0.35, True)
        self.fibre = finish_maps(look, "Fibre", [190, 170, 137], 0.58, False)
        self.shell = finish_maps(look, "Shell", [52, 106, 147], 0.325, False)

    def mesh(self, v, f, col=STEEL, finish="steel", parent="/World/Bar", smooth=False):
        hand = parent.startswith(("/World/left_", "/World/right_"))
        shell = hand and col[0] > 0.5
        if hand:
            col = (0.014, 0.02, 0.028) if finish == "rubber" else (0.029, 0.048, 0.069)
        mesh = super().mesh(v, f, col, finish, parent, smooth)
        if shell:
            texture, pitch = self.shell, 0.097
        elif parent == "/World/dish" and finish == "porcelain":
            texture, pitch = self.fibre, 0.225
        elif parent in ("/World/Bar", "/World/Scullery") and finish == "steel":
            texture, pitch = self.steel, 0.377
        else:
            return mesh
        if texture is self.fibre:
            # Project each face along its dominant axis. One oblique projection
            # stretches the short fibres on the walls into long wood grain.
            tri = v[f]
            facing = np.abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
            axes = np.array([[1, 2], [0, 2], [0, 1]])[facing.argmax(axis=1)]
            uv = np.take_along_axis(tri, np.repeat(axes[:, None], 3, axis=1), axis=2)
            bind(mesh, texture, uv / pitch + 0.5)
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
