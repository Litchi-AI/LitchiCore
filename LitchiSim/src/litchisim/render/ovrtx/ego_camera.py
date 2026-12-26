"""Pinhole views calibrated to the task videos, indexed by simulation frame."""

from pathlib import Path

import numpy as np
from pxr import Gf, UsdGeom
from scipy.spatial.transform import Rotation, Slerp


def ego_camera(stage, source, aspect, indices):
    """Interpolate the measured camera without retiming the simulation."""
    data = np.loadtxt(
        Path(source).with_name("camera.csv"), delimiter=",", skiprows=1, ndmin=2
    )
    samples = data[:, 0]
    cam = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 50.0))
    cam.CreateHorizontalApertureAttr(24.0 * aspect)
    cam.CreateVerticalApertureAttr(24.0)
    cam.CreateFocalLengthAttr(float(data[0, 8]))
    op = cam.AddTransformOp()
    rotation = Rotation.from_quat(data[:, 4:8])
    if len(samples) == 1:
        points = data[:, 1:4]
    else:
        frames = np.clip(np.asarray(indices), samples[0], samples[-1])
        rotation = Slerp(samples, rotation)(frames)
        points = np.stack(
            [np.interp(frames, samples, col) for col in data[:, 1:4].T], axis=1
        )
    for i, (position, basis) in enumerate(zip(points, rotation.as_matrix())):
        transform = np.eye(4)
        transform[:3, :3] = basis
        transform[:3, 3] = position
        value = Gf.Matrix4d(transform.T.tolist())
        if len(samples) == 1:
            op.Set(value)
        else:
            op.Set(value, i)
