"""Replay the recorded hinges, vase and arms in OVRTX at native time."""

from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from demos.household.watercolor.lighting import render_study
from demos.industrial.insole_trimming.replay import Replay

from .roses import flowers, glass
from .scene import M, make

FPS = 25


def cameras(sc, ts):
    sc.camera(
        [1.13, -1.54, 1.12], [0.12, -0.025, 0.261], 31, aspect=16 / 9, name="Wide"
    )
    eye = np.array([-0.20418, -0.67895, 0.635])
    sc.camera(
        eye,
        eye + [0.31025, 0.86635, -0.39139],
        95.52,
        aspect=1,
        name="Ego",
        up=[0.04495, 0.39787, 0.91634],
    )
    sc.camera(
        [0.300, 0.055, 0.423], [0.137, 0.149, 0.348], 20.5, aspect=1.12, name="Detail"
    )
    carry = np.array(
        [
            [0, -23, -10, 225, 115, -639, 299],
            [1.3, -19, -9, 229, 121, -638, 302],
            [1.83, -7, 4, 260, 147, -762, 341],
            [2.22, 13, 16, 310, 179, -897, 380],
            [2.97, 39, 33, 334, 212, -1019, 408],
            [3.55, 57, 56, 330, 222, -995, 419],
        ]
    )
    insert = np.array(
        [
            [3.25, 72, 95, 202, 95, -272, 180],
            [4.16, 77, 103, 188, 102, -239, 175],
            [4.47, 77, 103, 193, 91, -266, 187],
            [4.86, 78, 100, 200, 66, -301, 213],
        ]
    )
    release = np.array(
        [
            [4.74, 87, 86, 235, 4, -674, 301],
            [5.33, 84, 90, 222, -50, -624, 280],
            [5.84, 82, 88, 217, -106, -603, 284],
            [6.4, 81, 88, 207, -166, -557, 320],
            [7.34, 80, 90, 205, -237, -488, 407],
            [7.8, 80, 90, 205, -247, -487, 417],
        ]
    )
    p = np.empty((len(ts), 6))
    for mask, keys in [
        (ts < 3.28, carry),
        ((ts >= 3.28) & (ts < 4.80), insert),
        (ts >= 4.80, release),
    ]:
        p[mask] = PchipInterpolator(keys[:, 0], keys[:, 1:])(ts[mask]) * M
    p[(ts >= 4.8) & (ts < 5.64)] = [0.139, 0.146, 0.346, 0.153, -0.105, 0.092]
    sc.camera(p[:, 3:] + p[:, :3], p[:, :3], 36, aspect=16 / 9)


def stage(record, folder, indices=None):
    folder = Path(folder)
    with np.load(Path(record) / "record.npz", allow_pickle=False) as d:
        m = make(int(d["hz"]), float(d["young_pa"]), float(d["scale"]))
        if indices is None:
            indices = np.arange(0, len(d["qpos"]), 100 // FPS)
        q = d["qpos"][indices]
    path = folder / "roses.usdc"
    sc = Replay(path, m, q, FPS, worktop=(0.676, 0.545, 0.384))
    from .room import room

    room(sc)
    sc.robots()
    glass(sc)
    flowers(sc)
    cameras(sc, np.asarray(indices) / 100)
    sc.save()
    return path, len(q)


def movie(folder, view, python):
    # Replay the 100 Hz samples at 25 fps for a close look at the contact.
    detail = view == "detail"
    path, count = stage(folder, folder, np.arange(474, 594) if detail else None)
    name = {
        "contact": "ReleaseCamera",
        "wide": "Wide",
        "ego": "Ego",
        "detail": "Detail",
    }[view]
    return render_study(
        path,
        folder / view,
        count,
        python,
        name,
        size=(896, 800) if detail else (900, 900) if view == "ego" else (1280, 720),
        samples=24,
    )
