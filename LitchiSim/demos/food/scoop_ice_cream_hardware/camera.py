"""Fit the tray and receiving cup to the 755 by 480 hardware reference."""

import numpy as np
from scipy.optimize import least_squares


def fit_camera(config):
    p = config["pan"]
    x, y, z = p["position"]
    z += p["height"]
    a, b = np.asarray(p["rim_half_extents"]) + p["flange"]
    c = config["receiving_cup"]
    cx, cy, cz = c["position"]
    cz += c["height"]
    rr = c["top_radius"]
    landmarks = [
        [x, y + b, z],
        [x, y - b, z],
        [x - a, y, z],
        [x + a, y, z],
        [cx, cy, cz],
        [cx - rr, cy, cz],
        [cx + rr, cy, cz],
    ]
    pixels = [[346, 248], [348, 435], [138, 349], [549, 333], [353, 150], [302, 152], [404, 150]]
    origin = np.array([x, y + 0.045, z])
    az, el, dist, lens = -90.0, 61.0, 0.78, 43.0
    limits = ([-105.0, 45.0, -9.0, 0.38, -0.18, -0.18], [-75.0, 82.0, 9.0, 1.5, 0.18, 0.18])
    points = np.array(landmarks)
    target_pixels = np.asarray(pixels)

    def basis(params):
        a, e, r = np.deg2rad(params[:3])
        distance, du, dv = params[3:]
        axis = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        horizontal = np.array([-np.sin(a), np.cos(a), 0])
        up = np.cross(axis, horizontal)
        right = horizontal * np.cos(r) + up * np.sin(r)
        up = up * np.cos(r) - horizontal * np.sin(r)
        aim = origin + du * right + dv * up
        return right, up, axis, aim + axis * distance

    def project(params):
        right, up, axis, eye = basis(params)
        v = points - eye
        d = -v @ axis
        return np.c_[0.5 + v @ right / d * lens / 36.0, 0.5 - v @ up / d * lens / (36.0 * 480 / 755)] * [
            755.0,
            480.0,
        ]

    def residual(params):
        # Weak prior on the camera heading.
        return np.r_[(project(params) - target_pixels).ravel(), 0.55 * (params[0] - az)]

    fit = least_squares(residual, [az, el, 0.0, dist, 0.0, 0.0], bounds=limits)
    right, up, axis, eye = basis(fit.x)
    cam = np.eye(4)
    cam[:3, :3] = np.column_stack((right, up, axis))
    cam[:3, 3] = eye
    report = {
        "landmarks_xyz": points.tolist(),
        "reference_px": pixels,
        "projected_px": project(fit.x).tolist(),
        "rms_reprojection_px": float(np.sqrt(np.mean((project(fit.x) - target_pixels) ** 2))),
        "azimuth_deg": float(fit.x[0]),
        "elevation_deg": float(fit.x[1]),
        "roll_deg": float(fit.x[2]),
    }
    return cam, lens, report
