"""Locked studio views of the complete painting. Distances in millimetres."""

import numpy as np
from pxr import UsdGeom
from scipy.interpolate import PchipInterpolator as PchipInterpolator

from .scene import M

# Start time, working centre, relative eye, vertical field angle and f-number.
# Cut during travel; never depend on the current brush pose for the framing.
SHOTS = np.array([
    [0.00, -9, 66, 17, -221, 122, 358, 44, 9],
    [2.60, 48, -2, 9, -63, -119, 142, 30, 32],
    [6.00, 92, 18, 7, -136, -106, 224, 32, 16],
    [11.87, 21, -3, 4, -113, 73, 141, 24, 38],
    [17.97, 54, 45, 7, -87, -120, 211, 32, 18],
    [20.50, 45, -9, 4, -58, -116, 143, 28, 32],
    [26.23, 69, 63, 8, -216, 104, 233, 36, 28],
    [30.93, 31, -39, 5, -135, 85, 188, 31, 24],
    [36.50, 46, -36, 1, -47, -55, 257, 26.8, 24],
])


def view(sc, t):
    shot = SHOTS[np.searchsorted(SHOTS[:, 0], t, side="right") - 1]
    focus = shot[:, 1:4] * M
    eye = focus + shot[:, 4:7] * M
    sc.camera(eye, focus, 30.0, aspect=16 / 9, up=(0.12, 1, 0.42))
    camera = UsdGeom.Camera(sc.s.GetPrimAtPath("/World/ReleaseCamera"))
    # USD camera aperture and focal length are tenths of a scene unit.
    camera.GetVerticalApertureAttr().Set(0.24)
    camera.GetHorizontalApertureAttr().Set(0.24 * 16 / 9)
    for k, row in enumerate(shot):
        camera.GetFocalLengthAttr().Set(float(0.12 / np.tan(np.deg2rad(row[7] / 2))), k)
        camera.CreateFocusDistanceAttr().Set(float(np.linalg.norm(row[4:7]) * M), k)
        camera.CreateFStopAttr().Set(float(row[8]), k)
