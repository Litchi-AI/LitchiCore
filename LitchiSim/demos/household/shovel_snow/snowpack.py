"""Snow-cover height on the driveway, shared by the MPM patch sampler and the render-only snow around it.

Coordinates are in the shovel's start frame (origin at the blade lip on the paving, x along the push
heading, y to the left). The cover starts at the cleared edge x = 0 (a vertical face left by earlier
passes) and is ``depth`` deep with a gentle drift undulation of amplitude ``surface_noise``. The MPM
patch is the part inside ``x_range`` x ``y_range``; outside it the same surface is static set dressing.
"""
from __future__ import annotations

import numpy as np


def cover_height(cfg: dict, x: np.ndarray, y: np.ndarray, seed: int = 11) -> np.ndarray:
    """Snow depth at (x, y); zero on the cleared paving (x < 0, and y < ``cleared_right``: the strip
    right of the lane shovelled on an earlier pass)."""
    rng = np.random.default_rng(seed)
    noise = np.zeros_like(np.asarray(x, float))
    for k in range(6):
        kx, ky = rng.uniform(4.0, 14.0, 2) * rng.choice((-1.0, 1.0), 2)
        noise += np.sin(kx * x + ky * y + rng.uniform(0, 2 * np.pi)) / (k + 1.0)
    h = float(cfg["depth"]) + float(cfg["surface_noise"]) * noise
    covered = (np.asarray(x) >= 0.0) & (np.asarray(y) >= float(cfg["cleared_right"]))
    return np.where(covered, h, 0.0)


def in_patch(cfg: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    (x0, x1), (y0, y1) = cfg["x_range"], cfg["y_range"]
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)


def in_pile(pile: dict, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Inside the windrow of earlier shovelfuls on the cleared strip: a lumpy ridge along x at ``y``."""
    (x0, x1), yc = pile["x"], float(pile["y"])
    end = np.clip(np.minimum(x - x0, x1 - x) / 0.10, 0.0, 1.0)
    lumps = 1.0 + 0.18 * np.sin(23.0 * x + 3.0 * y) * np.sin(17.0 * y - 9.0 * x + 1.3)
    ridge = float(pile["height"]) * np.sqrt(end) * lumps * np.exp(-((y - yc) / float(pile["half_width"])) ** 2)
    return (z < ridge) & (ridge > 0.01)


def rest_depth(cfg: dict, points: np.ndarray) -> np.ndarray:
    """Depth (m) of the world points ``points`` below the undisturbed top of the snow (negative above it); the
    windrow of earlier shovelfuls is loose all the way through and counts as 0.2 m."""
    snow, motion = cfg["snow"], cfg["motion"]
    a = np.deg2rad(float(motion["yaw_deg"]))
    d = np.asarray(points, float)[:, :2] - np.asarray(motion["lip_start"], float)
    u, v = np.cos(a) * d[:, 0] + np.sin(a) * d[:, 1], -np.sin(a) * d[:, 0] + np.cos(a) * d[:, 1]
    cover = cover_height(snow, np.maximum(u, 0.0), np.maximum(v, float(snow["cleared_right"])))
    loose = v < float(snow["cleared_right"]) - 0.05
    return np.where(loose, 0.20, cover - np.asarray(points, float)[:, 2])


__all__ = ["cover_height", "in_patch", "in_pile", "rest_depth"]
