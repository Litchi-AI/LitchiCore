"""Fixed lenses and window light for the juice counter."""

from pathlib import Path

import numpy as np
from pxr import Sdf, UsdLux

from litchisim.render.ovrtx.film import area_light, film_camera, new_stage

from .arms import FPS
from .geometry import CENTERS


def photograph(stage, aspect, indices):
    """Use source indices even when rendering a sparse selection of frames."""
    first, second = np.c_[CENTERS, np.zeros(2)]
    shots = []
    for k in indices:
        if k < 63:
            shot = ((-0.69, -0.94, 0.516), (-0.025, 0.077, 0.158), first, 36, 4.0)
        elif k < 154:
            shot = (first + [-0.239, -0.210, 0.227], first + [-0.029, -0.007, 0.033], first, 55, 16)
        elif k < 240:
            shot = ((-0.415, -0.61, 0.38), (0.004, 0.021, 0.11), second, 43, 7.1)
        elif k < 343:
            shot = (second + [-0.156, -0.282, 0.182], second + [-0.029, -0.006, 0.037], second, 52, 14)
        else:
            shot = (second + [-0.261, -0.165, 0.248], second + [-0.038, -0.013, 0.020], second, 51, 16)
        shots.append(shot)
    eyes, targets, stocks, lens, stops = zip(*shots)
    focus = np.array(stocks) + [-0.023, 0, 0.022]
    cam = film_camera(stage, "/World/ReleaseCamera", eyes, targets, focus, lens, stops)
    cam.CreateHorizontalApertureAttr(20.25 * aspect)


def lighting(source):
    """The renderer loads lights from a separate environment layer."""
    path = Path(source).with_suffix(".lights.usda")
    stage = new_stage(path, fps=FPS)
    area_light(stage, "/World/Window", (1.16, 1.58), (-1.02, 0.48, 1.04),
               (0, 0, 0), 4610, (1.0, 0.954, 0.887))
    area_light(stage, "/World/Skylight", (1.28, 0.75), (0.46, -0.76, 1.33),
               (0.04, 0, 0.1), 2410, (0.83, 0.91, 1.0))
    area_light(stage, "/World/Pass", (1.20, 0.26), (0.53, 1.01, 0.78),
               (0, 0, 0.12), 3360, (1.0, 0.82, 0.60))
    area_light(stage, "/World/WallWash", (2.2, 0.75), (0.96, 0.94, 1.54),
               (1.78, 1.86, 0.1), 1540, (1.0, 0.93, 0.84))
    area_light(stage, "/World/FrontReturn", (0.62, 1.02), (-0.76, -1.23, 0.46),
               (0, 0, 0.09), 1420, (0.89, 0.93, 1.0))
    # A narrow window reflection for the wet cut faces, kept off the steel.
    strip = area_light(stage, "/World/Transom", (1.06, 0.13), (0.98, 0.86, 0.91),
                       (0, 0, 0.025), 14800, (1.0, 0.97, 0.91))
    link = UsdLux.LightAPI(strip.GetPrim()).GetLightLinkCollectionAPI()
    link.CreateIncludeRootAttr(False)
    link.CreateIncludesRel().SetTargets([Sdf.Path("/World/Pulp"), Sdf.Path("/World/Rind")])
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(140)
    stage.GetRootLayer().Save()
    return path
