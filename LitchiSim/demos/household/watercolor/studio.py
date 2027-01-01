"""Render-only timber workbench, studio storage and drawing implements."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import UsdGeom, UsdShade
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

from demos.household.bead_sweeping.tools import panels
from demos.household.toothpaste.objects import finish, profile
from demos.industrial.insole_trimming.replay import CARBON, CERAMIC, RUBBER, STEEL

from .appearance import detail, encode, linear, relief, texture
from .scene import M


def bench(sc, color):
    """Use the replay's exact table mesh. All distances on the top are in mm."""
    mat = sc.coat(color, "rubber")
    mesh = next(
        UsdGeom.Mesh(p) for p in sc.s.GetDefaultPrim().GetChildren()
        if p.IsA(UsdGeom.Mesh) and
        UsdShade.MaterialBindingAPI(p).GetDirectBinding().GetMaterialPath() == mat.GetPath()
    )
    # Replace the shared material's small demo swatch with a longer continuous grain.
    mesh.GetPrim().RemoveProperty("primvars:st")
    span = 768
    uv = np.asarray(mesh.GetPointsAttr().Get())[:, :2] / (span * M) + 0.5
    src = texture(sc, mesh, uv, "rubber", color, 0.49)
    src.Set("./wood_diffuseColor.png")
    for axis in "ST":
        src.GetPrim().GetAttribute("inputs:wrap" + axis).Set("repeat")

    rng = np.random.default_rng(345)
    size = 2048
    y, x = np.mgrid[:size, :size].astype("f")
    noise = rng.standard_normal(x.shape, dtype=np.float32)

    def streak(height, length):
        band = gaussian_filter(noise, (height, length), mode="wrap")
        return band / band.std()

    warp = 6 * zoom(rng.standard_normal((9, 5)).astype("f"), (size / 9, size / 5))
    path = y + warp + 1.3 * np.sin(0.016 * x + 0.045 * y)
    seams = (path // 283) * 0.9
    grain = 0.087 * streak(4.2, 39) + 0.078 * streak(0.7, 13) + 0.043 * streak(0.32, 4)
    grain = map_coordinates(grain, [path, x], order=1, mode="wrap")
    grain += 0.043 * np.sin(path * 0.49 + seams) + 0.034 * noise
    grain -= 0.38 * np.exp(-(((y + 11) % 283 - 1.3) / 1.5) ** 2)
    # Local scuffs, old splashes and a broken water ring by the rinse cup.
    xx, yy = (x / size - 0.5) * span, (y / size - 0.5) * span
    ring = np.hypot(xx + 125, yy - 149)
    grain -= 0.24 * np.exp(-((ring - 27.9) ** 2)) * np.clip(noise + 1, 0, 1)
    marks = Image.new("L", (size, size))
    pen = ImageDraw.Draw(marks)
    for _ in range(165):
        a, b = rng.uniform(0, size, 2)
        pen.line((a, b, a + rng.normal(0, 85), b + rng.normal(0, 56)), int(rng.integers(10, 64)))
    for cx, cy in [(-109, 105), (124, 200), (167, -7), (-198, 180), (4, 195)]:
        for _ in range(19):
            a, b = ((rng.normal([cx, cy], 12) / span + 0.5) * size).tolist()
            r = rng.exponential(1.75)
            pen.ellipse((a - r, b - r, a + r, b + r), int(rng.integers(60, 195)))
    wear = np.asarray(marks, dtype="f") / 255
    folder = Path(sc.s.GetRootLayer().realPath).parent
    wood = (1 + grain)[..., None] * color
    wood += (linear("303a39") - wood) * wear[..., None]
    encode(folder / "wood_diffuseColor.png", wood)
    normal = relief(grain - wear, 0.36)
    rough = 0.48 - 0.24 * grain + 0.19 * wear
    for channel, pixels in (("normal", normal), ("roughness", rough)):
        filename = f"wood_{channel}.png"
        Image.fromarray(np.uint8(255 * pixels[::-1].clip(0, 1))).save(folder / filename, compress_level=1)
        detail(sc, color, "rubber", channel, filename, repeat=True)


def vessel(sc, center, section, color, kind="glaze"):
    body = profile([(z, r, r) for z, r in section], n=56)
    points = np.roll(body, 2, axis=-1).reshape(-1, 3) + center
    sc.mesh(points * M, panels(*body.shape[:2], caps=kind == "glaze"), linear(color), kind, smooth=True)


def supplies(sc):
    # These sit to the left of the rinse cup, outside the hand sweep.
    center = np.array([-259, 122, 0])
    vessel(sc, center, [(0, 31), (4, 34), (89, 37), (92, 37), (93, 35),
                       (91, 33), (8, 30), (7, 29)], "375b5b")
    finish(sc, linear("375b5b"), "glaze", 0.22)
    for z in (12, 14, 82):
        vessel(sc, center, [(z, 34.1 + z * 0.036), (z + 1, 34.1 + z * 0.036),
                            (z + 1, 33), (z, 33)], "ceaa74", "metal")
    for dx, dy, height, color in [
        (-14, -17, 168, "b55229"), (-22, 9, 209, "273735"), (-3, 21, 189, "c9a767"),
        (10, -16, 154, "794432"), (16, 14, 193, "314446"), (1, 2, 212, "984539")
    ]:
        p = center + [dx * 0.6, dy * 0.6, 8]
        v = np.array([dx * 0.007, dy * 0.007, 1.0])
        for start, end, r, c, kind in [
            (0, height - 29, 3.2, color, "lacquer"),
            (height - 29, height - 11, 3.35, "bcbab5", "metal"),
            (height - 11, height, 3.15, "5a3b2b", "hair"),
        ]:
            ring = profile([(start, r, r), (end - 2, r, r), (end, 0.3, 0.3) if kind == "hair" else (end, r, r)])
            verts = ring[..., 1:] @ np.array([[1, 0, 0], [0, 1, 0]]) + ring[..., :1] * v
            sc.mesh((verts.reshape(-1, 3) + p) * M, panels(*ring.shape[:2], caps=True),
                    linear(c), kind, smooth=True)

    # Two sharpened pencils rest beyond the far edge of the pan set.
    for x, y, angle, color in [(-61, 236, 0.064, "9a4429"), (-37, 252, 0.092, "293839")]:
        direction = np.array([np.cos(angle), np.sin(angle), 0])
        lateral = np.array([-np.sin(angle), np.cos(angle), 0])
        for start, end, r1, r2, col in [
            (0, 3, 0.1, 0.9, "262424"), (3, 16, 0.9, 3.5, "dfb887"),
            (16, 166, 3.5, 3.5, color), (166, 168, 3.5, 3.5, "c99960"),
            (168, 176, 3.5, 3.5, "212c31"),
        ]:
            q = profile([(start, r1, r1), (end, r2, r2)], n=6)
            xyz = q[..., :1] * direction + q[..., 1:2] * lateral + q[..., 2:] * [0, 0, 1]
            sc.mesh((xyz.reshape(-1, 3) + [x, y, 3.04]) * M,
                    panels(2, 6, caps=True), linear(col), "pencil")


def studio(sc, worktop):
    sc.parent = "/World"
    bench(sc, worktop)
    supplies(sc)
    wood = linear("865536")
    plaster = linear("cfcbba")
    sc.box([0, 1.065, 0.62], [3.0, 0.05, 3.0], plaster, "rubber")
    sc.box([-1.25, 0, 0.62], [0.04, 2.1, 3.0], plaster, "rubber")
    sc.box([0, 1.026, -0.75], [2.5, 0.028, 0.10], wood, "rubber")
    for z in (0.06, 0.48, 0.9):
        sc.box([0, 0.917, z], [1.95, 0.243, 0.026], wood, "rubber")
        for x in (-0.8, -0.15, 0.6):
            sc.box([x, 0.935, z - 0.028], [0.024, 0.19, 0.030], CARBON, "metal")
        for i, color in enumerate(["473836", "778884", "875547", "b1a186", "374741"]):
            h = 0.235 + 0.035 * (i % 3)
            center = [-0.69 + i * 0.049 + 0.7 * z, 0.898, z + 0.013 + h / 2]
            sc.box(center, [0.047, 0.19, h], linear(color), "rubber")
            sc.box(np.array(center) - [0, 0.096, 0.05], [0.038, 0.003, 0.059], plaster, "rubber")
    finish(sc, CERAMIC, "", 0.29).GetInput("diffuseColor").Set((0.68, 0.69, 0.68))
    finish(sc, RUBBER, "rubber", 0.61)
    finish(sc, CARBON, "", 0.37)
    finish(sc, STEEL, "", 0.3).GetInput("metallic").Set(0.8)


def wear(sc, metal):
    """Fine machining on the ferrule and rubbed patches on the robot shells."""
    from .appearance import coordinates

    sc.flush()
    folder = Path(sc.s.GetRootLayer().realPath).parent
    rng = np.random.default_rng(133)
    y, x = np.mgrid[:512, :1024]
    for c, kind, label in [(metal, "metal", "brass"), (CERAMIC, "", "shell")]:
        material = sc.coat(c, kind).GetPath()
        for prim in sc.s.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            if UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath() != material:
                continue
            mesh = UsdGeom.Mesh(prim)
            p = np.array(mesh.GetPointsAttr().Get()) / M
            if label == "brass":
                uv = np.column_stack(((p[:, 0] + 75) / 32, (p[:, 2] + 0.61 * p[:, 1]) / 14 + 0.5))
            else:
                uv = np.column_stack((p[:, 0] + p[:, 1] * 0.51, p[:, 2] - p[:, 1] * 0.65)) / [60, 30]
            coordinates(sc, mesh, uv, kind, c)
        noise = rng.standard_normal(x.shape)
        haze = gaussian_filter(noise, 11, mode="wrap")
        haze /= haze.std()
        if label == "brass":
            cuts = gaussian_filter(noise, (8, 0.45), mode="wrap")
            rough = 0.218 + 0.035 * haze + 0.13 * cuts
            height = 0.14 * cuts
        else:
            radius = np.hypot((x - 710) * 1.44, y - 250 + 5 * haze)
            prints = np.sin(0.7 * radius) * np.exp(-((radius / 136) ** 2))
            rough = 0.31 + 0.016 * haze + 0.008 * noise + 0.031 * prints
            height = 0.008 * noise
        for channel, pixels in (("roughness", rough), ("normal", relief(height, 1))):
            filename = f"{label}_{channel}.png"
            Image.fromarray(np.uint8(255 * pixels[::-1].clip(0, 1))).save(folder / filename, compress_level=1)
            detail(sc, c, kind, channel, filename, repeat=True)
