"""Stationary dressing for the produce counter, outside the transfer path."""

import numpy as np
import trimesh

from .finish import coords, surface, wood
from .hardware import block, counter, cylinder


def static(stage, path, model, material, smooth=False):
    from demos.laboratory.trash_bag.export_replay import _mesh, _sample
    from pxr import Usd, UsdGeom

    mesh = _mesh(stage, path, model.faces, material)
    if smooth:
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    _sample(mesh, model.vertices, Usd.TimeCode.Default(), model.vertex_normals if smooth else None)
    return mesh


def market(stage, output):
    wood().save(output / "maple.png")
    maple = surface(stage, "Maple", (0.5, 0.3, 0.2), 0.44, texture="maple.png")

    def board(name, obj):
        mesh = static(stage, "/World/Counter/" + name, obj, maple)
        v = np.asarray(obj.vertices)
        coords(mesh, np.column_stack([0.5 + v[:, 0] / 2.4, 0.5 + (v[:, 1] - 0.1 + v[:, 2]) / 1.28]))

    board("Top", counter())
    # Tile field and ledge behind the working surface.
    grout = surface(stage, "Mortar", (0.11, 0.18, 0.17), 0.8)
    static(stage, "/World/Wall", block((4, 0.05, 2), (0, 0.846, 0.7)), grout)
    tiles = [
        surface(stage, f"Tile{i}", tuple(scale * np.array([0.049, 0.145, 0.143])), 0.29, coat=0.12)
        for i, scale in enumerate((0.86, 1.0, 1.09))
    ]
    rng = np.random.default_rng(147)
    tile = block((0.268, 0.017, 0.132), (0, 0, 0), 0.0035)
    groups = [[], [], []]
    for row in range(7):
        for i in range(-6, 6):
            position = (0.27 * (i + 0.5 * (row % 2)), 0.814, row * 0.134 + 0.067)
            groups[rng.integers(3)].append(tile.copy().apply_translation(position))
    for i, g in enumerate(groups):
        static(stage, f"/World/Glaze{i}", trimesh.util.concatenate(g), tiles[i])
    board("Ledge", block((2.32, 0.083, 0.038), (0, 0.758, 0.011), 0.002))
    # Low slatted market crate to the left. None of this set dressing moves.
    cx, cy = -0.557, 0.20
    box = []
    for level in (0.029, 0.087):
        for s in (-1, 1):
            box.append(block((0.348, 0.009, 0.050), (cx, cy + s * 0.117, level), 0.0012))
            box.append(block((0.009, 0.23, 0.05), (cx + s * 0.169, cy, level), 0.0012))
    for sx in (-1, 1):
        for sy in (-1, 1):
            box.append(block((0.022, 0.022, 0.133), (cx + sx * 0.153, cy + sy * 0.10, 0.067), 0.0015))
    box.append(block((0.335, 0.225, 0.012), (cx, cy, 0.055)))
    # Grain follows the long axis on each side of the crate.
    for i, obj in enumerate(box):
        v = np.asarray(obj.vertices)
        x, y, z = v.T
        if i < 8 and i % 4 >= 2:
            x, y = y, x
        mesh = static(stage, f"/World/Counter/Slat{i}", obj, maple)
        coords(mesh, np.column_stack([0.5 + 0.45 * x, 0.55 + 0.68 * z + 0.07 * y + 0.017 * i]))
    nails = surface(stage, "Nails", (0.20, 0.17, 0.10), 0.37, 0.6)
    fasteners = [
        cylinder(0.0026, 0.0012, (cx + sx * 0.153, cy - 0.122, level), 1)
        for sx in (-1, 1)
        for level in (0.029, 0.087)
    ]
    static(stage, "/World/Pins", trimesh.util.concatenate(fasteners), nails)
    rind = [
        surface(stage, f"Rind{i}", c, 0.42, coat=0.14)
        for i, c in enumerate(((0.95, 0.168, 0.014), (0.94, 0.288, 0.013), (0.79, 0.114, 0.008)))
    ]
    green = surface(stage, "Leaf", (0.068, 0.235, 0.034), 0.46)
    for j in range(3):
        for i in range(4):
            x, y = cx + (i - 1.5) * 0.073, cy + (j - 1) * 0.071
            r = rng.uniform(0.033, 0.035)
            position = np.array([x, y, 0.061 + r * 0.94])
            orange = trimesh.creation.icosphere(subdivisions=3, radius=r).apply_scale([1, 1, 0.94])
            static(
                stage,
                f"/World/Produce/M{i}{j}",
                orange.apply_translation(position),
                rind[(i + j) % 3],
                True,
            )
            stem = position + [0, 0, 0.94 * r]
            static(stage, f"/World/Produce/S{i}{j}", cylinder(0.002, 0.006, stem), green)
            if (i + j) % 2 == 0:
                leaf = trimesh.creation.icosphere(subdivisions=2, radius=1).apply_scale(
                    [0.025, 0.009, 0.0013]
                )
                leaf.apply_translation([0.024, 0, 0])
                leaf.apply_transform(trimesh.transformations.euler_matrix(0.42, -0.47, rng.uniform(0, 6)))
                static(stage, f"/World/Produce/L{i}{j}", leaf.apply_translation(stem), green, True)


def lighting(path):
    from pxr import Gf, Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    dome = UsdLux.DomeLight.Define(stage, "/MarketLighting/Ambient")
    dome.CreateIntensityAttr(214.0)
    dome.CreateColorAttr((0.83, 0.91, 1.0))
    for name, pos, width, height, intensity, color in [
        ("Window", (-0.64, -0.57, 0.94), 0.87, 0.74, 3550.0, (1.0, 0.945, 0.86)),
        ("Rim", (0.48, 0.55, 0.83), 0.32, 0.86, 5200.0, (1.0, 0.96, 0.88)),
        ("Bounce", (0.77, -0.57, 0.46), 0.35, 0.65, 1570.0, (0.81, 0.91, 1.0)),
    ]:
        light = UsdLux.RectLight.Define(stage, "/MarketLighting/" + name)
        light.CreateWidthAttr(width)
        light.CreateHeightAttr(height)
        light.CreateIntensityAttr(intensity)
        light.CreateColorAttr(color)
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos), Gf.Vec3d(0, 0, 0.2), Gf.Vec3d(0, 0, 1))
        light.AddTransformOp().Set(matrix.GetInverse())
    sun = UsdLux.DistantLight.Define(stage, "/MarketLighting/Sun")
    sun.CreateIntensityAttr(530.0)
    sun.CreateAngleAttr(6.5)
    sun.CreateColorAttr((1.0, 0.97, 0.90))
    sun.AddRotateXYZOp().Set(Gf.Vec3f(35.0, -38.0, -12.0))
    stage.GetRootLayer().Save()
