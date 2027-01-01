"""Replay sampled joints, beam tips and paper-local pigment in OVRTX."""

from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from demos.household.bead_sweeping.visual import render
from demos.industrial.insole_trimming.replay import Replay

from .appearance import paper
from .garden_view import view as garden_view
from .lighting import RATE
from .objects import GOLD, _palette, hair, handle, palette, utensils
from .painting import blend, dyes, write_sheet
from .scene import TRAY, WELLS, M, make
from .studio import studio, wear
from .wash import BLOT, PAPER

FPS = 50
ASPECT = 16 / 9


def cameras(sc, t, pan, garden=False):
    # Reference projection fitted at 6.44 s. The footage does not supply calibration.
    eye = np.array([-0.0278, -0.128, 0.4673])
    forward = np.array([0.032, 0.368, -0.929])
    up = (0.251, 0.895, 0.365)
    sc.camera(eye, eye + forward, 50.2, aspect=ASPECT, up=up, name="Ego")
    sc.camera(
        [0.95, -1.34, 1.14], [0.124, -0.114, 0.25], 38.0, aspect=ASPECT, name="Wide"
    )
    if garden:
        garden_view(sc, t)
        return
    px, py, _ = TRAY + WELLS[pan]
    # Retain the workplane context on approach, then clear the palm for each mark.
    eyes = np.tile(eye, (len(t), 1))
    focus = np.tile(eye + forward, (len(t), 1))
    lenses = np.full(len(t), 36.0)
    mask = t >= 0.94
    keys = np.array(
        [
            [0.94, px, py, 25, -55, -111, 107, 29],
            [1.36, px, py, 21, -55, -111, 104, 25],
            [1.94, px, py, 21, -55, -111, 104, 25],
            [2.18, px, py - 6, 32, -55, -109, 109, 29],
            [2.44, 76, 47, 36, -55, -107, 118, 34],
            [2.69, 66, 4, 22, -55, -104, 125, 32],
            [2.98, 62, -8, 8, -52, -100, 119, 25],
            [3.68, 62, -9, 6, -52, -100, 119, 25],
            [4.34, 52, -24, 6, -87, -69, 121, 25],
            [6.34, 52, -24, 6, -87, -69, 121, 25],
            [7.2, 52, -24, 6, -87, -69, 121, 25],
        ]
    )
    cam = PchipInterpolator(keys[:, 0], keys[:, 1:])(t[mask])
    focus[mask] = cam[:, :3] * M
    eyes[mask] = focus[mask] + cam[:, 3:6] * M
    lenses[mask] = cam[:, 6]
    sc.camera(eyes, focus, 36.0, aspect=ASPECT, up=(0.09, 0.32, 0.94))
    lens = sc.s.GetPrimAtPath("/World/ReleaseCamera").GetAttribute("focalLength")
    for k, value in enumerate(lenses):
        lens.Set(float(12 / np.tan(np.deg2rad(value / 2))), k)


def stage(folder, indices=None):
    folder = Path(folder)
    with np.load(folder / "record.npz", allow_pickle=False) as record:
        data = dict(record)
    pattern = str(data.get("pattern", "swatch"))
    garden = pattern == "garden"
    fps = RATE if garden else FPS
    if indices is None:
        # Select the nearest recorded sample for every exposure, including bend and dye.
        frames = np.arange(round(len(data["qpos"]) * fps / 100))
        indices = np.rint(frames * 100 / fps).astype(int)
    indices = np.asarray(indices)
    t = indices * 0.01
    model = make(1 / int(data["hz"]), pattern)
    path = folder / (pattern + ".usdc")
    worktop = (0.293, 0.156, 0.084)
    sc = Replay(path, model, data["qpos"][indices], fps, worktop=worktop)
    if garden:
        studio(sc, worktop)
    sc.robots()
    if garden:
        _palette(sc, textured=True)
    else:
        palette(sc)
    utensils(sc, clean=garden)
    sample = indices * (int(data["film_hz"]) // 100)
    if garden:
        for key in (PAPER, BLOT):
            write_sheet(sc, data, t, key)
        contents = data["inventory"][sample]
        held = contents[:, 0]
        mixture = blend(contents[:, 1:], dyes(data["pans"]))
        pan = -1
    else:
        paper(sc, data, t)
        held = data["held_kg"][sample]
        pan = int(data["pan"])
        mixture = None
    handle(sc)
    hair(sc, float(data["young_pa"]), data["bend"][indices], held, pan, mixture)
    if garden:
        wear(sc, GOLD)
    cameras(sc, t, pan if pan >= 0 else 6, garden)
    sc.save()
    return path, len(t)


def movie(folder, view, python):
    path, count = stage(folder)
    name = {"contact": "ReleaseCamera", "ego": "Ego", "wide": "Wide"}[view]
    if path.stem == "garden":
        from .lighting import _render_garden

        return _render_garden(path, folder / view, count, python, name)
    return render(
        path,
        folder / view,
        count,
        FPS,
        view=name,
        python=python,
        resolution=(1280, 720),
        samples=10,
    )
