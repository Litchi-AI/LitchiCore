"""Photography of the E222 finishing table in a daylight laundry."""

import numpy as np
import trimesh as tm
from pxr import Gf, Sdf, UsdLux, UsdShade
from scipy.interpolate import PchipInterpolator

from litchisim.render.ovrtx.film import area_light, film_camera, new_stage

from . import textiles


def camera(stage, frames):
    """Track the hands from the open end of the table, clear of both elbows."""
    # Source frame, eye, target, focal length, focus height and aperture.
    shots = np.array([
        [0, -1.32, 0.32, 0.84, -0.04, 0, 0.155, 39, 0.045, 2.8],
        [43, -1.02, 0.13, 1.00, -0.065, 0, 0.075, 43, 0.08, 4.8],
        [113, -0.65, -0.12, 1.24, -0.045, 0, 0.035, 44, 0.035, 5.6],
        [214, -0.65, -0.14, 1.24, -0.03, 0, 0.034, 44, 0.04, 5.6],
        [264, -0.70, -0.10, 1.25, -0.028, 0, 0.04, 46, 0.035, 5.6],
        [315, -0.77, -0.155, 1.21, -0.02, 0, 0.10, 47, 0.11, 5.0],
        [389, -0.90, -0.32, 1.07, -0.015, 0, 0.055, 44, 0.05, 5.6],
        [409, -0.94, -0.36, 1.07, -0.012, 0, 0.07, 43, 0.055, 5.6],
        [427, -1.03, -0.70, 0.97, 0.04, 0, 0.185, 43, 0.21, 5.0],
        [449, -1.04, -0.91, 0.82, 0.02, 0, 0.21, 48, 0.24, 4.5],
        [470, -1.17, -0.94, 0.84, -0.19, 0, 0.195, 46, 0.21, 4.5],
        [485, -1.22, -0.84, 0.96, -0.32, -0.03, 0.126, 43, 0.123, 4.0],
        [505, -1.22, -0.66, 1.00, -0.33, -0.035, 0.09, 44, 0.07, 4.5],
        [551, -1.17, -0.42, 1.025, -0.316, -0.035, 0.076, 45, 0.05, 5.6],
        [621, -1.09, -0.23, 1.14, -0.313, -0.045, 0.070, 44, 0.04, 5.6],
        [682, -1.075, -0.18, 1.11, -0.30, -0.035, 0.061, 44, 0.04, 5.6],
        [738, -1.16, -0.30, 1.04, -0.28, -0.01, 0.074, 44, 0.04, 5.0],
    ])
    values = PchipInterpolator(shots[:, 0], shots[:, 1:])(frames)
    target = values[:, 3:6]
    focus = target.copy()
    focus[:, 2] = values[:, 7]
    film_camera(stage, "/World/ReleaseCamera", values[:, :3], target, focus,
                values[:, 6], values[:, 8] * 0.80)


def daylight(path):
    stage = new_stage(path, fps=25)
    dome = UsdLux.DomeLight.Define(stage, "/Light/Sky")
    dome.CreateIntensityAttr(92)
    dome.CreateColorAttr(Gf.Vec3f(0.85, 0.91, 1.0))
    area_light(stage, "/Light/Window", (1.24, 1.09), (0.36, 1.38, 0.99),
               (-0.12, 0, 0), 5470, (0.91, 0.955, 1))
    area_light(stage, "/Light/Work", (1.10, 0.26), (0.92, -0.65, 1.1),
               (0, 0, 0), 3980, (1, 0.80, 0.63))
    area_light(stage, "/Light/Fill", (1.3, 1.12), (-1.55, -0.95, 1.45),
               (0, 0, 0), 1750, (0.96, 0.975, 1.0))
    area_light(stage, "/Light/Transom", (0.44, 1.4), (-0.93, 1.37, 0.72),
               (-0.25, 0, 0.12), 1450, (1.0, 0.86, 0.73))
    sun = UsdLux.DistantLight.Define(stage, "/Light/Day")
    sun.CreateIntensityAttr(530)
    sun.CreateAngleAttr(12)
    sun.CreateColorAttr(Gf.Vec3f(1, 0.89, 0.73))
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-56, -19, 0))
    stage.GetRootLayer().Save()


def finishes(bar):
    """Retain robot meshes and transforms. Refine the original colour groups."""
    for (color, finish), mat in bar.palette.items():
        surface = UsdShade.Shader.Get(bar.s, mat.GetPath().AppendChild("surface"))
        if finish == "satin":
            shell = color[0] > 0.5
            surface.GetInput("roughness").Set(0.30 if shell else 0.39)
            if shell:
                surface.GetInput("diffuseColor").Set(Gf.Vec3f(0.71, 0.725, 0.72))
                surface.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.18)
                surface.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.24)
        elif finish == "steel":
            surface.GetInput("metallic").Set(0.86)
            surface.GetInput("roughness").Set(0.25)
    textiles.housings(bar)


def room(scene):
    """Static millwork and stacked washer at the far wall."""
    enamel = (0.74, 0.735, 0.70)
    oak = (0.41, 0.236, 0.121)
    gasket = (0.016, 0.021, 0.023)
    steel = (0.53, 0.55, 0.55)
    sea = (0.16, 0.29, 0.28)
    scene.box((1.8, 0, 0.65), (0.05, 6, 3), (0.68, 0.62, 0.52), "vinyl")
    scene.box((0, -1.98, 0.65), (4, 0.05, 3), (0.52, 0.51, 0.47), "vinyl")
    for y in (-0.74, 0.60, 1.25):
        scene.box((1.45, y, -0.35), (0.61, 0.64, 0.84), sea, "satin")
        scene.box((1.13, y, -0.32), (0.024, 0.63, 0.76), sea, "satin")
        scene.box((1.44, y, 0.09), (0.69, 0.65, 0.04), oak, "vinyl")
        for h in (0.52, 0.90, 1.26):
            scene.box((1.55, y, h), (0.44, 0.65, 0.027), oak, "vinyl")
        scene.box((1.104, y, 0.003), (0.022, 0.23, 0.014), steel, "steel")
        for side in (-1, 1):
            scene.box((1.12, y + 0.105 * side, 0.004), (0.036, 0.012, 0.017), steel)
    for h in (-0.34, 0.52):
        y = -0.075
        scene.box((1.44, y, h), (0.64, 0.63, 0.85), enamel, "porcelain")
        scene.box((1.115, y, h + 0.32), (0.02, 0.62, 0.14), enamel, "porcelain")
        scene.box((1.103, y - 0.17, h + 0.32), (0.008, 0.21, 0.09), gasket, "polish")
        for x, z, r, thickness, color, kind in [
            (1.09, 0.32, 0.048, 0.034, steel, "steel"),
            (1.065, 0.32, 0.043, 0.02, enamel, "porcelain"),
            (1.11, -0.03, 0.235, 0.03, gasket, "rubber"),
            (1.086, -0.03, 0.226, 0.035, steel, "steel"),
            (1.06, -0.03, 0.188, 0.024, gasket, "rubber"),
            (1.045, -0.03, 0.163, 0.012, (0.026, 0.051, 0.062), "polish"),
        ]:
            disc = tm.creation.cylinder(radius=r, height=thickness, sections=96)
            scene.mesh(disc.vertices[:, [2, 0, 1]] + [x, y, h + z], disc.faces,
                       color, kind)
        glass = tm.creation.icosphere(subdivisions=4)
        scene.mesh(glass.vertices * [0.032, 0.165, 0.165] + [1.045, y, h - 0.03],
                   glass.faces, (0.06, 0.09, 0.1), "glass", smooth=True)
        for angle in np.linspace(-2.35, 2.35, 13):
            point = [1.1, y + 0.061 * np.sin(angle), h + 0.32 + 0.061 * np.cos(angle)]
            scene.cylinder(point, 0.002, 0.009, gasket, "rubber", axis=0)
        scene.box((1.10, y + 0.18, h + 0.32), (0.012, 0.22, 0.112), steel, "steel")
        scene.box((1.092, y + 0.18, h + 0.32), (0.013, 0.215, 0.106), enamel, "porcelain")
        scene.box((1.083, y + 0.18, h + 0.35), (0.01, 0.107, 0.009), gasket, "rubber")

    for i in range(-3, 3):
        for j in range(2):
            tone = 0.31 + np.sin(i * 5 + j) * 0.017
            scene.box((i * 0.58, 1.08 + j * 0.58, -0.766), (0.577, 0.577, 0.008),
                      (tone, tone * 0.93, tone * 0.84), "satin")

    # Painted return wall, deep reveals and the divided side window.
    scene.box((0, 1.90, -0.25), (4, 0.08, 1.1), (0.58, 0.56, 0.50), "vinyl")
    scene.box((1.40, 1.9, 1.20), (1.2, 0.08, 1.8), (0.58, 0.56, 0.50), "vinyl")
    scene.box((-0.10, 1.87, 0.29), (1.89, 0.22, 0.047), oak, "vinyl")
    for x in (-1, -0.4, 0.2, 0.8):
        scene.box((x, 1.9, 1.1), (0.039, 0.08, 1.60), enamel, "porcelain")
    scene.box((-0.10, 1.90, 1.00), (1.83, 0.08, 0.034), enamel, "porcelain")
    scene.box((0.1, 1.84, -0.72), (3.4, 0.044, 0.10), oak, "vinyl")
    # Tile joints, a towel pile and refill bottles on the bench.
    for i in range(10):
        for j in range(3):
            scene.box((1.764, 0.345 + 0.127 * i, 0.17 + j * 0.129),
                      (0.018, 0.124, 0.126), (0.67, 0.683, 0.645), "porcelain")
    for i, color in enumerate(((0.24, 0.38, 0.36), (0.57, 0.61, 0.53), enamel)):
        towel = tm.creation.box(extents=[0.255, 0.31, 0.022])
        core = towel.vertices
        ball = tm.creation.icosphere(subdivisions=2, radius=0.019)
        cloth = tm.convex.convex_hull((core[:, None, :] + ball.vertices).reshape(-1, 3))
        cloth.apply_transform(tm.transformations.rotation_matrix(0.083 * (1 - 2 * i), [0, 0, 1]))
        scene.mesh(cloth.vertices + [1.32, 0.51 + 0.013 * i, 0.14 + 0.06 * i],
                   cloth.faces, color, "vinyl", smooth=True)
    for x, y, scale, tint in (
        (1.39, 0.93, 1.15, (0.28, 0.12, 0.047)),
        (1.26, 0.83, 0.84, enamel),
        (1.35, -0.57, 1.24, sea),
        (1.27, -0.7, 0.90, (0.49, 0.31, 0.16)),
    ):
        profile = np.array([[0, 0], [.048, 0], [.053, .006], [.053, .181], [.051, .19],
                            [.044, .199], [.027, .212], [.024, .218], [.024, .23], [0, .23]])
        bottle = tm.creation.revolve(profile * scale, sections=48)
        scene.mesh(bottle.vertices + [x, y, .11], bottle.faces, tint, "porcelain", smooth=True)
        scene.cylinder((x, y, .11 + .107 * scale), .0534 * scale, .091 * scale,
                       (0.69, 0.64, 0.53), "vinyl")
        scene.cylinder((x, y, .11 + .244 * scale), .029 * scale, .032 * scale,
                       gasket, "vinyl")
